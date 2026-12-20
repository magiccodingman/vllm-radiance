"""Explicit, scoped canonical QSA experiment for the pinned Qwen4 runtime."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import logging
import os
from pathlib import Path

_SCOPE = ContextVar("radiance_qsa_scope", default=None)
_LOG = logging.getLogger(__name__)
_BASE_IMAGE = "sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5"


def live_graph_boundary(callback):
    """Keep the already-registered stock callback when the graph repair is off."""
    if os.getenv("RADIANCE_QWEN4_LIVE_GRAPH_METADATA") != "1":
        return callback
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    return eager_break_during_capture(callback)


@lru_cache(maxsize=1)
def configuration():
    owner = os.getenv("RADIANCE_CANONICAL_QSA_OWNER")
    if owner is None:
        return None
    if os.getenv("RADIANCE_QWEN4_LIVE_GRAPH_METADATA") != "1":
        raise ValueError("canonical QSA requires the live graph metadata callbacks")
    from qwen_r9700_lab.qsa_reference_bundle import load_bundle

    bundle = load_bundle(Path(os.environ["RADIANCE_CANONICAL_QSA_BUNDLE"]),
                         os.environ["RADIANCE_CANONICAL_QSA_SHA256"])
    if not owner or bundle["image"] != _BASE_IMAGE:
        raise ValueError("canonical QSA configuration does not match its pinned base")
    return owner, bundle


@contextmanager
def projection_scope(batch, mode):
    """Bind one real prefill owner to the eager QSA seam inside PIECEWISE."""
    config = configuration()
    if config is None:
        yield
        return
    from qwen_r9700_lab.projection_ownership import projection_owner
    from qwen_r9700_lab.qsa_reference_bundle import resolve_owned_prefill

    owner, bundle = config
    requests = batch.req_ids
    if not any(projection_owner(request, {owner: None}) for request in requests):
        yield
        return
    focal = resolve_owned_prefill(bundle, owner, requests, batch.positions.tolist(),
                                 batch.query_start_loc.tolist(), graph_mode=mode,
                                 padded_rows=batch.num_tokens_after_padding)
    if focal is None:
        yield
        return
    if _SCOPE.get() is not None:
        raise ValueError("canonical QSA scope is already active")
    calls = set()
    token = _SCOPE.set((bundle, focal, batch.num_tokens, calls))
    try:
        yield
        if calls != set(bundle["sites"]):
            raise ValueError("canonical QSA prefill missed a sealed projection site")
        _LOG.info("canonical QSA used for %d rows at %d sites", focal.stop - focal.start, len(calls))
    finally:
        _SCOPE.reset(token)


def substitute(indexer, hidden, raw_q, raw_k):
    scope = _SCOPE.get()
    layer = str(indexer.layer_id)
    if scope is None or layer not in scope[0]["sites"]:
        return raw_q, raw_k

    import torch
    from bf16_partials_device import fused_partition_center
    from qsa_exact_operation_panel import build_partitioned_exact_projection, digest, row_digest
    from qwen_r9700_lab.qsa_reference_bundle import admit_cell

    bundle, focal, packed, calls = scope
    linear = indexer.index_qk_proj
    weight = linear.weight
    values = hidden, raw_q, raw_k, weight
    if (layer in calls or torch.cuda.is_current_stream_capturing()
            or tuple(tuple(value.shape) for value in values)
            != ((packed, 2048), (packed, 512), (packed, 128), (640, 2048))
            or any(value.dtype != torch.bfloat16 for value in values)
            or linear.bias is not None
            or type(linear.quant_method).__name__ != "UnquantizedLinearMethod"
            or torch.distributed.get_world_size() != 2):
        raise ValueError("canonical QSA received an unsupported projection descriptor")
    measured = {name: row_digest(value[focal]) for name, value in zip(
        ("input", "raw-q", "raw-k"), values[:3], strict=True)}
    reference = admit_cell(bundle, int(layer), torch.distributed.get_rank(), packed,
                           focal.start, focal.stop - focal.start, digest(weight), measured)
    joint = "q" in reference
    projector = getattr(indexer, "_radiance_canonical_qsa_project", None)
    if projector is None:
        projector, _, _ = build_partitioned_exact_projection(
            (weight if joint else weight[512:]).contiguous(), fused_center=fused_partition_center)
        indexer._radiance_canonical_qsa_project = projector
    output = projector(hidden[focal])
    exact_k = output[:, 512:] if joint else output
    if digest(exact_k) != reference["k"] or (joint and digest(output[:, :512]) != reference["q"]):
        raise ValueError("canonical QSA projection disagrees with its independent reference")
    key = raw_k.clone()
    key[focal].copy_(exact_k)
    query = raw_q
    if joint:
        query = raw_q.clone()
        query[focal].copy_(output[:, :512])
    calls.add(layer)
    return query, key

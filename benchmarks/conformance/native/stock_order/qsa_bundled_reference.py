"""Use a certified QSA route in the owner-aware PIECEWISE research seam."""
import json
import os
from pathlib import Path

from bf16_partials_device import fused_partition_center
from qsa_exact_operation_panel import build_partitioned_exact_projection, digest, row_digest
from qwen_r9700_lab.natural_telemetry import exact_native_id
from qwen_r9700_lab.qsa_reference_bundle import (
    PEER_GEOMETRY_PLACEMENT, PLACEMENT, SPAN, admit_cell, load_bundle,
)

ROOT = Path("/width-layer-captures")
BUNDLE = load_bundle(Path(os.environ["RADIANCE_QSA_REFERENCE_BUNDLE"]),
                     os.environ["RADIANCE_QSA_REFERENCE_BUNDLE_SHA256"])
if BUNDLE["image"] != os.environ["RADIANCE_QSA_REFERENCE_IMAGE"]:
    raise ValueError("QSA reference bundle is sealed to a different image")
_CALIBRATION = os.getenv("RADIANCE_QSA_REFERENCE_CALIBRATION", "0")
if _CALIBRATION not in {"0", "1", "peer-geometry"}:
    raise ValueError("unknown QSA reference calibration mode")
_CERTIFICATES = {}
_SCOPE = None


def begin(receipt, requests=(), *, apply=True):
    global _SCOPE
    if _SCOPE is not None:
        raise ValueError("previous QSA owner scope has not cleared")
    if receipt is None or receipt["mode"] != "PIECEWISE":
        return
    native, = [request for request in requests if exact_native_id(request, receipt["owner"])]
    routes = {int(layer) for layer in BUNDLE["sites"]} if apply else set()
    _SCOPE = dict(receipt, native=native, routes=routes, calls=set())


def finish():
    global _SCOPE
    scope, _SCOPE = _SCOPE, None
    if scope is not None and scope["calls"] != scope["routes"]:
        raise ValueError("owned QSA reference sites did not execute exactly once")


def substitute(indexer, hidden, raw_q, raw_k):
    layer = indexer.layer_id
    if _SCOPE is None or layer not in _SCOPE["routes"]:
        return raw_q, raw_k

    import torch

    packed, first, span = (_SCOPE[key] for key in ("packed", "physical", "owned"))
    values = hidden, raw_q, raw_k, indexer.index_qk_proj.weight
    weight = values[-1]
    if (layer in _SCOPE["calls"] or torch.cuda.is_current_stream_capturing()
            or tuple(tuple(t.shape) for t in values) != ((packed, 2048), (packed, 512), (packed, 128), (640, 2048))
            or any(t.dtype != torch.bfloat16 for t in values)
            or indexer.index_qk_proj.bias is not None
            or type(indexer.index_qk_proj.quant_method).__name__ != "UnquantizedLinearMethod"):
        raise ValueError("live QSA projection does not match the sealed descriptor")
    rank = torch.distributed.get_rank()
    focal = slice(first, first + span)
    peer = (slice(first), slice(first + span, None))
    measured = {name: row_digest(value[focal]) for name, value in zip(
        ("input", "raw-q", "raw-k"), values[:3], strict=True)}
    weight_hash = digest(weight)
    if _CALIBRATION != "0":
        reference = independently_certify(layer, rank, packed, first, span, hidden[focal],
                                          weight, weight_hash, measured)
    else:
        reference = admit_cell(BUNDLE, layer, rank, packed, first, span, weight_hash, measured)
    joint = "q" in reference
    projector = getattr(indexer, "radiance_exact_key_project", None)
    if projector is None:
        projector, _, _ = build_partitioned_exact_projection(
            (weight if joint else weight[512:]).contiguous(), fused_center=fused_partition_center)
        indexer.radiance_exact_key_project = projector
    projected = projector(hidden[focal])
    exact_k = projected[:, 512:] if joint else projected
    key_hash = digest(exact_k)
    if key_hash != reference["k"]:
        raise ValueError("GPU K projection differs from the independent reference")
    key = replace_owned(raw_k, exact_k, focal, peer)
    query = raw_q
    if joint:
        exact_q = projected[:, :512]
        query_hash = digest(exact_q)
        if query_hash != reference["q"]:
            raise ValueError("GPU index Q projection differs from the independent reference")
        query = replace_owned(raw_q, exact_q, focal, peer)
        append(f"qsa{layer}-query-applied", rank, dict(owner=_SCOPE["owner"], packed=packed,
               physical=first, span=span, reference_sha256=query_hash, peer_query_stock=True,
               changed_query_rows=changed(raw_q[focal], exact_q)))
    _SCOPE["calls"].add(layer)
    public = {key: value for key, value in _SCOPE.items() if key not in ("native", "routes", "calls")}
    append("qsa-piecewise-owned-key", rank, dict(public, calls=1, layer=layer,
           reference_key_sha256=key_hash, changed_key_rows=changed(raw_k[focal], exact_k),
           raw_query_stock=not joint, peer_key_stock=True))
    return query, key


def independently_certify(layer, rank, packed, first, span, hidden, weight, weight_hash, measured):
    """Certify fresh operands using an already-qualified descriptor, before applying it."""
    import torch
    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

    site = BUNDLE["sites"][str(layer)]
    placement = PLACEMENT
    if _CALIBRATION == "peer-geometry":
        from qsa_prefill_owner_audit import HOLDOUT_MARKER

        if not HOLDOUT_MARKER.is_file():
            raise ValueError("peer geometry calibration requires its explicit owner marker")
        placement = PEER_GEOMETRY_PLACEMENT
    if (span != SPAN or first != placement.get(str(packed)) or str(rank) not in site["ranks"]
            or weight_hash != site["weight"]):
        raise ValueError("fresh QSA operands are outside the existing descriptor and weight scope")
    address = (layer, rank, measured["input"])
    if address not in _CERTIFICATES:
        if len(_CERTIFICATES) >= 2 * len(BUNDLE["sites"]):
            raise ValueError("fresh reference certification exceeded the bounded operand count")
        joint = "q" in site["pieces"]
        weight_host = (weight if joint else weight[512:]).detach().contiguous().cpu()
        parts = []
        for batch in hidden.detach().contiguous().cpu().split(512):
            certified, proof = certify_fp64_bf16_projection(batch, weight_host)
            if proof["failed_coordinates"]:
                raise ValueError("fresh QSA projection failed independent certification")
            parts.append(certified)
        projection = torch.cat(parts)
        result = {"k": digest(projection[:, 512:] if joint else projection)}
        if joint:
            result["q"] = digest(projection[:, :512])
        _CERTIFICATES[address] = result
    result = _CERTIFICATES[address]
    append("qsa-fresh-reference", rank, dict(owner=_SCOPE["owner"], layer=layer, packed=packed,
           first_row=first, rows=measured, weight=weight_hash, reference=result))
    return result


def replace_owned(stock, exact, focal, peer):
    import torch

    output = stock.clone()
    output[focal].copy_(exact)
    if not all(torch.equal(output[section], stock[section]) for section in peer):
        raise ValueError("QSA reference changed peer values")
    return output


def changed(stock, exact):
    import torch

    return int((stock.view(torch.int16) != exact.view(torch.int16)).any(dim=1).sum())


def append(stream, rank, payload):
    with (ROOT / f"{stream}-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(payload), file=out)


def selector_receipt(position, positions):
    if _SCOPE is None:
        return None
    from prefill_selector_receipt import SelectorReceipt

    offset = position - 10880
    row = _SCOPE["physical"] + offset
    if (not 0 <= offset < _SCOPE["owned"] or positions.shape != (_SCOPE["packed"],)
            or int(positions[row]) != position
            or _SCOPE["calls"] != {layer for layer in _SCOPE["routes"] if layer <= 11}):
        raise ValueError("live selector does not own the expected cutoff row")
    return SelectorReceipt(11 in _SCOPE["calls"]), _SCOPE["native"], row, None

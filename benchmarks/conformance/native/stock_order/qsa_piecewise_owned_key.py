"""Guarded layer-11 exact K substitution inside the live-metadata QSA seam."""
import json
import os
from pathlib import Path

from bf16_partials_device import fused_partition_center
from qsa_exact_operation_panel import build_partitioned_exact_projection, digest, row_digest
from qwen_r9700_lab.natural_telemetry import exact_native_id


ROOT = Path("/width-layer-captures")
_SCOPE = None


def begin(receipt, requests=(), *, apply=True):
    global _SCOPE
    if _SCOPE is not None:
        raise ValueError("previous QSA owner scope has not cleared")
    if receipt is not None and receipt["mode"] == "PIECEWISE":
        native = [request for request in requests if exact_native_id(request, receipt["owner"])]
        if len(native) > 1 or (requests and not native):
            raise ValueError("live QSA owner does not resolve to one native request")
        calibrate = os.getenv("RADIANCE_QSA_PIECEWISE_CALIBRATE_KEY") == "1"
        if apply and calibrate:
            raise ValueError("stock reference capture and canonical K substitution must run separately")
        _SCOPE = dict(receipt, calls=0, apply=apply, calibrate=calibrate, native=native[0] if native else None)


def finish():
    global _SCOPE
    scope, _SCOPE = _SCOPE, None
    if scope is not None and scope["calls"] != int(scope["apply"] or scope["calibrate"]):
        raise ValueError("live PIECEWISE owner did not execute exactly one layer-11 K intervention")


def substitute(indexer, hidden, raw_q, raw_k):
    if _SCOPE is None or not (_SCOPE["apply"] or _SCOPE["calibrate"]) or indexer.layer_id != 11:
        return raw_q, raw_k
    import torch

    if torch.cuda.is_current_stream_capturing():
        raise ValueError("live canonical K diagnostic requires the QSA eager seam")
    packed, first, span = (_SCOPE[field] for field in ("packed", "physical", "owned"))
    if (_SCOPE["calls"] or span != 1424 or hidden.shape != (packed, 2048)
            or raw_q.shape != (packed, 512) or raw_k.shape != (packed, 128)):
        raise ValueError("unexpected PIECEWISE layer-11 owner descriptor")
    layer = indexer.index_qk_proj
    weight = layer.weight
    if (weight.shape != (640, 2048) or layer.bias is not None
            or any(value.dtype != torch.bfloat16 for value in (hidden, raw_q, raw_k, weight))
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"):
        raise ValueError("unsupported layer-11 QSA projection")

    rank = torch.distributed.get_rank()
    focal = slice(first, first + span)
    measured = {name: row_digest(value[focal]) for name, value in
                (("input", hidden), ("raw-q", raw_q), ("raw-k", raw_k))}
    if _SCOPE["calibrate"]:
        from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

        refs, rationals = [], 0
        for rows in hidden[focal].detach().cpu().split(512):
            exact, proof = certify_fp64_bf16_projection(rows, weight[512:].detach().cpu())
            if proof["failed_coordinates"]:
                raise ValueError("held-out independent reference failed")
            rationals += len(proof["rational_coordinates"])
            refs.append(exact)
        reference = torch.cat(refs)
        _SCOPE["calls"] += 1
        with (ROOT / f"qsa-piecewise-key-reference-rank{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(owner=_SCOPE["owner"], packed=packed, first_row=first,
                                  rows=measured, weight=digest(weight), rational_words=rationals,
                                  focal_k_reference=digest(reference))), file=out)
        return raw_q, raw_k
    seal = json.loads(Path(__file__).with_name("qsa-layer11-owned-seal.json").read_text())
    expected = seal["ranks"][str(rank)][str(packed)]
    if (seal["layer"] != 11 or seal["span"] != span or expected["first_row"] != first
            or measured != expected["rows"] or digest(weight) != seal["weight"]):
        raise ValueError("live layer-11 owner or stock operands differ from the sealed reference")

    project = getattr(indexer, "radiance_exact_key_project", None)
    if project is None:
        project, _, _ = build_partitioned_exact_projection(
            weight[512:].contiguous(), fused_center=fused_partition_center)
        indexer.radiance_exact_key_project = project
    timing = os.getenv("RADIANCE_QSA_OWNED_KEY_TIMING") == "1"
    if timing:
        start, projected, assembled = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
    exact = project(hidden[focal])
    if timing:
        projected.record()
    key = raw_k.clone()
    key[focal].copy_(exact)
    if timing:
        assembled.record()

    realized = digest(exact)
    if realized != expected["focal_k_reference"]:
        raise ValueError("GPU K projection disagrees with the independently certified focal reference")
    if not all(torch.equal(key[part], raw_k[part]) for part in (slice(first), slice(first + span, None))):
        raise ValueError("exact K substitution escaped the owner scope")
    changed = int((key[focal].view(torch.int16) != raw_k[focal].view(torch.int16)).any(dim=1).sum())
    _SCOPE["calls"] += 1
    with (ROOT / f"qsa-piecewise-owned-key-rank{rank}.jsonl").open("a") as out:
        public_scope = {key: value for key, value in _SCOPE.items() if key not in {"native", "apply", "calibrate"}}
        if timing:
            public_scope.update(projection_ms=start.elapsed_time(projected),
                                assembly_ms=projected.elapsed_time(assembled),
                                total_ms=start.elapsed_time(assembled))
        print(json.dumps(dict(public_scope, reference_key_sha256=realized, changed_key_rows=changed,
                              raw_query_stock=True, peer_key_stock=True)), file=out)
    return raw_q, key


def selector_receipt(position, positions):
    """Bind the old cutoff observer to the authenticated live prefill span."""
    if _SCOPE is None or _SCOPE["native"] is None:
        return None
    from prefill_selector_receipt import SelectorReceipt

    offset = position - 10880
    if not 0 <= offset < _SCOPE["owned"] or positions.shape != (_SCOPE["packed"],):
        raise ValueError("unexpected PIECEWISE cutoff observer geometry")
    row = _SCOPE["physical"] + offset
    if int(positions[row]) != position or _SCOPE["calls"] != int(_SCOPE["apply"] or _SCOPE["calibrate"]):
        raise ValueError("live selector does not own the expected cutoff row")
    return SelectorReceipt(_SCOPE["apply"]), _SCOPE["native"], row, None

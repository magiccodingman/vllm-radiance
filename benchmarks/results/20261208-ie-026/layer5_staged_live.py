"""Guarded focal-only staged HC-up admission for the layer-five serving witness."""

from hashlib import sha256
import json
import os
from pathlib import Path


RECEIPT = "c245039988bd3583c1380e98a6cc1f18885642b66598876616fd8b927c8159f2"
SHAPES = ((2164, 0), (2168, 4), (2292, 128))


def read_reference(path, rank, rows, start, *, expected_sha256=RECEIPT):
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("oversized HC-up reference receipt")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("staged HC-up reference identity changed")
    refs = json.loads(raw)["ranks"]
    reference = next(r for r in refs if r["rank"] == rank)
    plan = next(p for p in reference["plans"] if (p["rows"], p["start"]) == (rows, start))
    check = next(c for c in reference["screen"]["comparisons"] if c["rows"] == rows)
    if plan["span"] != 2164 or check["exact_word_mismatches"] or check["held_out_mismatches"]:
        raise ValueError("invalid staged HC-up reference contract")
    return reference["weight_sha256"], plan, check


def apply(lowrank, gate, weight, positions, *, site="attention"):
    if site == "attention":
        prefix = "layer5-staged"
        mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER5_STAGED")
        reference_hash = RECEIPT
    elif site == "mlp":
        prefix = "layer5-mlp-staged"
        mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER5_MLP_STAGED")
        reference_hash = os.getenv("RADIANCE_DIAGNOSTIC_LAYER5_MLP_REFERENCE")
    elif site in ("layer6-attention", "layer6-mlp", "layer7-attention", "layer7-mlp", "layer8-attention", "layer8-mlp", "layer9-attention", "layer9-mlp", "layer10-attention", "layer10-mlp", "layer11-attention", "layer11-mlp", "layer12-attention", "layer12-mlp"):
        prefix = f"{site}-staged"
        environment = "RADIANCE_DIAGNOSTIC_" + site.replace("-", "_").upper()
        mode = os.getenv(environment + "_STAGED")
        reference_hash = os.getenv(environment + "_REFERENCE")
    else:
        raise ValueError("unsupported staged HC-up site")
    if not mode:
        return
    if mode not in ("noop", "candidate") or not reference_hash or len(reference_hash) != 64:
        raise ValueError("invalid layer-five diagnostic mode or reference identity")

    import torch
    from ie026_qwen4_prefill_boundary import focal_prefill_start, mix_digest
    from qwen_r9700_lab.hc_up_staged import prepare
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range

    rows = lowrank.shape[0]
    if rows not in (2164, 2168, 2292):
        return
    root = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    rank = torch.distributed.get_rank()
    if (torch.distributed.get_world_size() != 2 or rank not in (0, 1)
            or not lowrank.is_cuda or torch.cuda.is_current_stream_capturing()
            or tuple(lowrank.shape) != (rows, 256) or tuple(weight.shape) != (8192, 256)
            or tuple(gate.shape) != (rows, 8192)
            or positions.shape[-1] != rows or positions.device != lowrank.device
            or any(t.dtype != torch.bfloat16 or t.device != lowrank.device
                   or not t.is_contiguous() for t in (weight, lowrank, gate))):
        raise ValueError("layer-five trial requires the frozen eager TP2 descriptor")
    start = focal_prefill_start(positions, rows)
    if (rows, start) not in SHAPES:
        raise ValueError("unexpected layer-five focal placement")
    event = len(list(root.glob(f"{prefix}-rank{rank}-*.json")))
    if event >= 6:
        raise ValueError("layer-five trial exceeds the six permitted waves")
    record = dict(rank=rank, event=event, rows=rows, start=start, mode=mode,
                  status="stock-bypass" if rows == 2168 else mode)
    if rows == 2168:
        record["packed_before"] = record["packed_after"] = mix_digest(gate)
    else:
        weight_hash, plan, check = read_reference(root / f"{prefix}-reference.json", rank, rows, start,
                                                  expected_sha256=reference_hash)
        end = start + plan["span"]
        focal = gate[start:end]
        if (mix_digest(lowrank) != plan["input_sha256"] or mix_digest(weight) != weight_hash
                or mix_digest(focal) != plan["gate_sha256"]):
            raise ValueError("layer-five packed input, weight or stock focal output changed")
        if torch.cuda.mem_get_info(lowrank.device)[0] < 512 * 1024**2:
            raise ValueError("layer-five staged replay requires 512 MiB free device memory")
        validate_bf16_certificate_range(lowrank.detach().cpu())
        validate_bf16_certificate_range(weight.detach().cpu())
        peers = mix_digest(gate[:start]), mix_digest(gate[end:])
        with torch.inference_mode():
            candidate = torch.empty_like(gate)
            # Invocation-local buffers avoid sharing workspace across streams or waves.
            operation = prepare(weight, rows=rows, workspace_bytes=48 << 20,
                                backend="experimental-mhm-staged")
            operation(lowrank, candidate)
            packed = mix_digest(candidate)
            if packed != check["packed_candidate_sha256"]:
                raise ValueError("layer-five staged full output differs from sealed reference")
            if mode == "candidate":
                focal.copy_(candidate[start:end])
        readback = mix_digest(focal)
        expected = check["focal_candidate_sha256"] if mode == "candidate" else plan["gate_sha256"]
        if readback != expected or peers != (mix_digest(gate[:start]), mix_digest(gate[end:])):
            raise ValueError("layer-five focal readback or peer rows changed")
        record.update(candidate=packed, focal_after=readback, peers=peers,
                      stock_focal=plan["gate_sha256"], workspace_bytes=operation.workspace_bytes)
    with (root / f"{prefix}-rank{rank}-{event}.json").open("x") as out:
        json.dump(record, out)

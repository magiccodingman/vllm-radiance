"""Opt-in research shadow for authenticated Qwen4 HC-up combine calls."""

import json
import os
from pathlib import Path


# Sites with exact-sample, permutation, and cross-geometry receipts in
# a12-hcup-certified-family-screen.json. TP2 replicates these weights.
WEIGHTS = {
    "layer1-mlp": "bcd6f34604b787256473b80143d5daeeb02d9dd54d2dc769e8b38649a1317b2e",
    "layer2-attention": "f9419af64b1cb8991a03274b71bdc34915bd73088a2cc4505243d70c6626cc10",
    "layer2-mlp": "bc896100e6649d5af7fed867414c9bdedcc2853210fb88fd317fafd9d584d898",
}
_events = 0


def select_plan(receipt, site, rank, rows, start):
    if (site not in WEIGHTS or rank not in (0, 1) or receipt["rank"] != rank
            or receipt.get("site", site) != site or receipt["weight_sha256"] != WEIGHTS[site]):
        raise ValueError("HC-up shadow site, rank or checkpoint custody mismatch")
    plans = receipt["full_intervention_plan"]
    if sorted((p["rows"], p["start"], p["span"]) for p in plans) != [
        (2164, 0, 2164), (2292, 128, 2164)
    ]:
        raise ValueError("HC-up shadow requires the sealed full focal pair")
    for plan in plans:
        if (rows, start) == (plan["rows"], plan["start"]):
            return plan
    raise ValueError("HC-up shadow placement mismatch")


def compare_packed_focal(project, packed, start, span, digest, readback=None):
    """Run separately so only one full candidate output is live at a time."""
    full = project(packed)
    full_hash = digest(full[start:start + span])
    if readback is not None:
        readback(full[start:start + span])
    del full
    focal = project(packed[start:start + span])
    focal_hash = digest(focal)
    if readback is not None:
        readback(focal)
    if full_hash != focal_hash:
        raise ValueError("HC-up shadow focal-only output differs from full-pack slice")
    return focal_hash


def shadow(layer, family, lowrank, gate, weight, positions):
    global _events
    selected = os.environ["RADIANCE_DIAGNOSTIC_HC_UP_SHADOW"]
    if selected not in WEIGHTS:
        raise ValueError("unsupported experimental HC-up shadow site")
    site = f"layer{layer}-{family}"
    rows = lowrank.shape[0]
    if selected != site or rows not in (2164, 2292):
        return
    import torch
    from ie026_qwen4_prefill_boundary import focal_prefill_start, mix_digest
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range
    from replay_qwen4_attention_hc_up import partitioned_hc_up

    rank = torch.distributed.get_rank()
    if (torch.distributed.get_world_size() != 2 or _events >= 6 or lowrank.device.type != "cuda"
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_properties(lowrank.device).gcnArchName.split(":")[0] != "gfx1201"
            or tuple(lowrank.shape) != (rows, 256) or tuple(gate.shape) != (rows, 8192)
            or tuple(weight.shape) != (8192, 256)
            or any(x.device != lowrank.device or x.dtype != torch.bfloat16 or not x.is_contiguous()
                   for x in (lowrank, gate, weight)) or positions.device != lowrank.device
            or positions.shape[-1] != rows):
        raise ValueError("HC-up shadow exceeds the screened descriptor or event count")
    root = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    path = root / f"hc-up-{site}-plan-rank-{rank}.json"
    if path.stat().st_size > 128 * 1024:
        raise ValueError("oversized HC-up shadow plan")
    start = focal_prefill_start(positions, rows)
    plan = select_plan(json.loads(path.read_text()), site, rank, rows, start)
    span = plan["span"]
    if (mix_digest(weight) != WEIGHTS[site] or mix_digest(lowrank) != plan["input_sha256"]
            or mix_digest(gate[start:start + span]) != plan["gate_sha256"]):
        raise ValueError("HC-up shadow operand or stock focal output differs from sealed history")
    # The output bound is 2292*8192*2 bytes. The backend caps each partial
    # workspace at 32 MiB and M64; headroom also covers other eager temporaries.
    if torch.cuda.mem_get_info(lowrank.device)[0] < 512 * 1024**2:
        raise ValueError("HC-up shadow requires 512 MiB free device memory")
    validate_bf16_certificate_range(weight.detach().cpu())
    validate_bf16_certificate_range(lowrank.detach().cpu())
    readback = None
    captured_words = []
    witness_mode = os.getenv("RADIANCE_DIAGNOSTIC_HC_UP_WITNESS")
    if witness_mode:
        from hc_up_witness_words import LIVE_DIGEST, MANIFEST_DIGEST, authenticated_words, classify, read_words, verify_operands
        if witness_mode != "1" or site != "layer2-attention":
            raise ValueError("HC-up witness collection requires the sealed layer2-attention site")
        witnesses = authenticated_words(rank, path.read_bytes())
        verify_operands(witnesses, lowrank[start:start + span], weight, mix_digest)
        stock_words = read_words(gate[start:start + span], witnesses)
        def readback(value):
            captured_words.append(read_words(value, witnesses))

    before = mix_digest(gate)
    with torch.inference_mode():
        project = partitioned_hc_up(weight, lowrank.device)
        candidate = compare_packed_focal(lambda x: project(x, weight), lowrank, start, span, mix_digest, readback)
    if mix_digest(gate) != before:
        raise ValueError("HC-up shadow altered stock output or peers")
    result = dict(site=site, rank=rank, rows=rows, focal_start=start, focal_span=span,
                  weight_sha256=WEIGHTS[site], packed_input_sha256=plan["input_sha256"],
                  focal_input_sha256=mix_digest(lowrank[start:start + span]),
                  stock_packed_gate_sha256=before, stock_focal_gate_sha256=plan["gate_sha256"],
                  candidate_focal_sha256=candidate, historical_repaired_focal_sha256=plan["expected_gate_sha256"],
                  historical_repair_agrees=candidate == plan["expected_gate_sha256"])
    if witness_mode:
        if candidate != LIVE_DIGEST or len(captured_words) != 2 or captured_words[0] != captured_words[1]:
            raise ValueError("HC-up witness packed/focal words or prior live candidate digest changed")
        result["witness_manifest_sha256"] = MANIFEST_DIGEST
        result["candidate_words"] = classify(witnesses, stock_words, captured_words[0])
    with (root / f"hc-up-partitioned-shadow-{site}-rank{rank}-{_events}.json").open("x") as output:
        json.dump(result, output)
    _events += 1

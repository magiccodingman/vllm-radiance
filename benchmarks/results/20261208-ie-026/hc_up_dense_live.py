"""One bounded research intervention on the approved layer-two attention witness."""

from hashlib import sha256
import json
import os
from pathlib import Path

from hc_up_partitioned_shadow import WEIGHTS, select_plan
from hc_up_witness_words import LIVE_DIGEST, authenticated_words, classify, read_words, verify_operands


PREFIX_CORRECTIONS = frozenset((
    "qsa-attention-mix-full-intervene-enabled", "qsa-mlp-mix-full-intervene-enabled",
    "qsa-layer0-moe-projection-intervene-enabled", "qsa-layer1-attention-mix-intervene-enabled",
    "qsa-layer1-mlp-mix-intervene-enabled", "qsa-layer1-moe-projection-intervene-enabled",
    "qsa-layer1-ple-kv-intervene-enabled",
))
_event = 0


def guard_prefix(root):
    if {p.name for p in root.glob("*intervene-enabled")} != PREFIX_CORRECTIONS:
        raise ValueError("dense live HC requires exactly the frozen causal prefix")


def apply_focal(focal, candidate, mode, digest, target=LIVE_DIGEST):
    if mode not in ("noop", "candidate") or digest(candidate) != target:
        raise ValueError("dense candidate differs from independent certificate or mode")
    if mode == "candidate":
        focal.copy_(candidate)
    return digest(focal)


def apply_layer2_attention(lowrank, gate, weight, positions):
    global _event
    mode = os.getenv("RADIANCE_DIAGNOSTIC_HC_UP_DENSE_LIVE")
    if not mode:
        return
    if mode not in ("noop", "candidate"):
        raise ValueError("unknown dense HC trial mode")
    from ie026_qwen4_prefill_boundary import focal_prefill_start, mix_digest
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range
    from replay_qwen4_attention_hc_up import partitioned_hc_up
    import torch

    rows = lowrank.shape[0]
    if rows not in (2164, 2168, 2292):
        return
    root = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    guard_prefix(root)
    rank = torch.distributed.get_rank()
    if (torch.distributed.get_world_size() != 2 or rank not in (0, 1) or _event >= 6
            or lowrank.device.type != "cuda" or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_properties(lowrank.device).gcnArchName.split(":")[0] != "gfx1201"
            or any(x.dtype != torch.bfloat16 or x.device != lowrank.device or not x.is_contiguous()
                   for x in (weight, lowrank, gate))
            or tuple(weight.shape) != (8192, 256) or tuple(lowrank.shape) != (rows, 256)
            or tuple(gate.shape) != (rows, 8192) or positions.shape[-1] != rows
            or positions.device != lowrank.device):
        raise ValueError("dense HC-up requires the exact eager TP2 descriptor")
    start = focal_prefill_start(positions, rows)
    record = dict(rank=rank, rows=rows, start=start, event=_event, mode=mode)
    before = mix_digest(gate)
    if rows == 2168:
        if start != 4:
            raise ValueError("M2168 stock bypass placement changed")
        record.update(status="stock-bypass", packed_before=before, packed_after=mix_digest(gate))
    else:
        site = "layer2-attention"
        file = root / f"hc-up-{site}-plan-rank-{rank}.json"
        if file.stat().st_size > 128*1024:
            raise ValueError("oversized sealed HC plan")
        plan_bytes = file.read_bytes()
        witnesses = authenticated_words(rank, plan_bytes)
        plan = select_plan(json.loads(plan_bytes), site, rank, rows, start)
        end = start + plan["span"]
        focal = gate[start:end]
        operand = lowrank[start:end]
        if (mix_digest(lowrank) != plan["input_sha256"] or mix_digest(weight) != WEIGHTS[site]
                or mix_digest(focal) != plan["gate_sha256"]
                or mix_digest(operand) != "10f1f3c3c70c04d2d8faef77999957ca6f7a34a9041784a3bf7a22e4ad543ab1"):
            raise ValueError("dense live HC-up operand, weight or stock history changed")
        verify_operands(witnesses, operand, weight, mix_digest)
        if torch.cuda.mem_get_info(lowrank.device)[0] < 512*1024**2:
            raise ValueError("dense HC-up requires 512 MiB of free device memory")
        validate_bf16_certificate_range(operand.detach().cpu())
        validate_bf16_certificate_range(weight.detach().cpu())
        peers = (mix_digest(gate[:start]), mix_digest(gate[end:]))
        with torch.inference_mode():
            project = partitioned_hc_up(weight, weight.device)
            exact = project(operand, weight)
            if (exact.dtype != torch.bfloat16 or exact.shape != focal.shape or exact.device != gate.device
                    or not exact.is_contiguous()):
                raise ValueError("dense HC candidate descriptor changed")
            words = classify(witnesses, read_words(focal, witnesses), read_words(exact, witnesses))
            if not all(w["agrees"] for w in words):
                raise ValueError("dense HC candidate failed integer word readback")
            readback = apply_focal(focal, exact, mode, mix_digest)
        if (readback != (LIVE_DIGEST if mode == "candidate" else plan["gate_sha256"])
                or peers != (mix_digest(gate[:start]), mix_digest(gate[end:]))):
            raise ValueError("dense HC-up readback or peer rows changed")
        after = mix_digest(gate)
        if mode == "noop" and after != before:
            raise ValueError("dense HC-up no-op mutated packed stock")
        record.update(status=mode, input_sha256=plan["input_sha256"], weight_sha256=WEIGHTS[site],
                      plan_sha256=sha256(plan_bytes).hexdigest(), stock=plan["gate_sha256"],
                      candidate=LIVE_DIGEST, focal_after=readback, packed_before=before,
                      packed_after=after, peer_sha256=peers,
                      witness_words=words)
    with (root / f"layer2-attention-dense-live-rank{rank}-{_event}.json").open("x") as out:
        json.dump(record, out)
    _event += 1

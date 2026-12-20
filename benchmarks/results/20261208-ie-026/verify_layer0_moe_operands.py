"""Verify the provenance and layout of the bounded MoE operand capture."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_attention_hc_up_intervention import assess_moe_branches, read_lines


MATCHED = (0, 1, 2, 4, 5)
PROJECTIONS = ("router", "shared-down_proj", "shared-gate")
LAYER4_STAGES = {"router-input": 2048, "router": 256, "shared-gate_up_proj": 512,
                 "shared-down_proj-input": 256, "shared-down_proj": 2048,
                 "shared-gate-input": 2048, "shared-gate": 1, "shared-output": 2048,
                 "experts-output": 2048, "final-output": 2048}


def verify_layer4_groups(result, rank):
    if rank not in (0, 1) or len(result) != 6:
        raise ValueError("layer-four diagnostic requires a complete TP2 rank panel")
    schedule = []
    for group in result:
        if list(group) != list(LAYER4_STAGES):
            raise ValueError("unexpected native layer-four MoE stages or order")
        rows = group["final-output"]["rows"]
        for stage, width in LAYER4_STAGES.items():
            record = group[stage]
            if (record["rank"] != rank or record["rows"] != rows
                    or record["row_shape"] != [width] or record["dtype"] != "torch.bfloat16"):
                raise ValueError("layer-four MoE rank, precision or layout mismatch")
        for source in ("router-input", "shared-down_proj-input"):
            if group[source]["focal_start"] != rows - 2164 and rows in (2164, 2292):
                raise ValueError("layer-four MoE operand placement mismatch")
        schedule.append(rows)
    if schedule[:3] != [2164] * 3 or schedule[3] not in (2164, 2168, 2292) or schedule[4:] != [2292] * 2:
        raise ValueError("layer-four MoE matched wave geometry missing")
    return schedule


def groups(root, rank, *, layer=0):
    result = []
    pending = []
    for item in read_lines(root, f"layer{layer}-moe-rank-{rank}.jsonl"):
        pending.append(item)
        if item["stage"] == "final-output":
            result.append({item["stage"]: item for item in pending})
            if len(result[-1]) != len(pending):
                raise ValueError("duplicate MoE stages")
            pending = []
    if pending or len(result) != 6:
        raise ValueError("incomplete MoE capture")
    if layer in (4, 5, 6, 7, 8, 9, 10, 11, 12):
        schedule = verify_layer4_groups(result, rank)
        if layer in (5, 6, 7, 8, 9, 10, 11, 12) and schedule != [2164, 2164, 2164, 2168, 2292, 2292]:
            raise ValueError("late-layer MoE capture does not match the frozen schedule")
    return result


def verify_operand(root, rank, sample, record, *, prefix="moe", name=None):
    operand = record["operand"]
    stage = record["stage"] if name is None else name
    rows = record["rows"]
    width, = record["row_shape"]
    start = record["focal_start"]
    expected_name = f"{prefix}-rank{rank}-case{sample}-{stage}.raw"
    if (operand["file"] != expected_name or operand["shape"] != [rows, width]
            or not 0 <= start <= rows - 2164 or rows * width * 2 > 10 * 1024**2
            or record["dtype"] != "torch.bfloat16"):
        raise ValueError("MoE operand descriptor or byte extent mismatch")
    path = root / "observations" / expected_name
    info = path.stat()
    if path.is_symlink() or info.st_mode & 0o077 or info.st_size != rows * width * 2:
        raise ValueError("MoE operand custody mismatch")
    whole = sha256()
    with path.open("rb") as source:
        while block := source.read(256 * 1024):
            whole.update(block)
        if whole.hexdigest() != operand["sha256"]:
            raise ValueError("packed operand checksum mismatch")
        expected = [(i, min(i + 64, 2164)) for i in range(0, 2164, 64)]
        if [(block["start"], block["stop"]) for block in record["history"]] != expected:
            raise ValueError("incomplete MoE focal span")
        for block in record["history"]:
            first, stop = block["start"], block["stop"]
            source.seek((start + first) * width * 2)
            if sha256(source.read((stop - first) * width * 2)).hexdigest() != block["sha256"]:
                raise ValueError("packed operand differs from frozen focal row fingerprint")
    return {"shape": operand["shape"], "sha256": operand["sha256"], "focal_start": start}


def assess(frozen, current, *, layer=0, boundary_only_baseline=False):
    if boundary_only_baseline and layer != 4:
        raise ValueError("boundary-only comparison is scoped to layer four")
    schedule = None
    branches = assess_moe_branches(frozen, current, layer=layer)
    observations = []
    for rank in (0, 1):
        prior = None if boundary_only_baseline else groups(frozen, rank, layer=layer)
        observed = groups(current, rank, layer=layer)
        if layer == 4:
            actual = [g["final-output"]["rows"] for g in observed]
            if schedule is not None and actual != schedule:
                raise ValueError("layer-four MoE TP ranks disagree on packing")
            schedule = actual
        samples = []
        prefix = "moe" if layer == 0 else f"layer{layer}-moe"
        for sample in MATCHED:
            new = observed[sample]
            if prior is not None and any(new[stage] != item for stage, item in prior[sample].items()):
                raise ValueError("MoE operand capture changed an original module output")
            router = verify_operand(current, rank, sample, new["router-input"], prefix=prefix)
            shared_down = verify_operand(current, rank, sample, new["shared-down_proj-input"], prefix=prefix)
            if new["shared-gate-input"]["packed_sha256"] != router["sha256"]:
                raise ValueError("shared gate and router require different packed operands")
            samples.append({"sample": sample, "router_and_shared_gate": router,
                            "shared_down": shared_down})
        weights = {}
        for stage in PROJECTIONS:
            path = current / "observations" / f"layer{layer}-moe-weight-{stage}-rank-{rank}.json"
            if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 8192:
                raise ValueError("MoE checkpoint manifest custody mismatch")
            receipt = json.loads(path.read_bytes())
            if receipt["rank"] != rank or receipt["stage"] != stage:
                raise ValueError("MoE weight manifest belongs to a different site")
            weights[stage] = receipt
        observations.append({"rank": rank, "samples": samples, "weights": weights})
    return {"branches": branches, "observations": observations,
            "baseline": "wire-and-decoder-boundaries" if boundary_only_baseline else "traced-branches"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--layer", type=int, choices=(0, 1, 2, 3, 4), default=0)
    parser.add_argument("--boundary-only-baseline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.frozen, args.current, layer=args.layer,
                            boundary_only_baseline=args.boundary_only_baseline), indent=2))

"""Compare router and shared expert branches after frozen HC-down substitution."""

import argparse
import json
from pathlib import Path
import re

from assess_grouped_hc_down_causal import assess as assess_causal
from assess_grouped_projection_operands import read_json
from qwen_r9700_lab.natural_telemetry import exact_native_id

REQUIRED = {"input", "router", "shared-gate_up_proj", "shared-down_proj", "shared-gate",
            "shared-output", "output"}


def select(records, rank, sequence, rows, offset):
    owner = f"ie026-mhm-check-{sequence}"
    wave = [row for row in records if exact_native_id(row["request"], owner)]
    if (len(wave) != len(REQUIRED) or {x["stage"] for x in wave} != REQUIRED
            or (wave[0]["stage"], wave[-1]["stage"]) != ("input", "output")):
        raise ValueError(f"unexpected MoE trace stages for {owner}")
    for row in wave:
        blocks = row["history"]
        if ((row["rank"], row["rows"], row["focal_start"]) != (rank, rows, offset)
                or [(x["start"], x["stop"]) for x in blocks] != [(0, 64), (64, 128)]
                or any(not re.fullmatch(r"[a-f0-9]{64}", x["sha256"]) for x in blocks)):
            raise ValueError(f"invalid MoE row history for {owner}")
    return wave


def assess(stock, control, observed):
    for file in ("solo-serving", "solo-grouped-comparison"):
        if read_json(control, file) != read_json(observed, file):
            raise ValueError(f"MoE observer changed {file}")
    fields = ("mode", "focal_first", "focal", "peer")
    a, b = (read_json(path, "grouped-serving") for path in (control, observed))
    if len(a) != 6 or len(b) != 6 or any(any(x[k] != y[k] for k in fields) for x, y in zip(a, b, strict=True)):
        raise ValueError("MoE observer changed grouped wires")
    causal = assess_causal(stock, observed)
    comparisons = []
    for rank in (0, 1):
        path = observed / "capture" / f"layer0-moe-rank-{rank}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if len(records) != 3 * len(REQUIRED):
            raise ValueError(f"unexpected MoE trace size for rank {rank}")
        solo = select(records, rank, 100, 128, 0)
        for sequence, offset in ((2, 0), (5, 128)):
            mixed = select(records, rank, sequence, 256, offset)
            equal = {}
            for left, right in zip(solo, mixed, strict=True):
                if any(left[k] != right[k] for k in ("stage", "dtype", "row_shape")):
                    raise ValueError("MoE observer stage descriptor changed")
                equal[left["stage"]] = left["history"] == right["history"]
            if not equal["input"]:
                raise ValueError("MoE input differs after the authenticated HC-down substitution")
            comparisons.append(dict(rank=rank, offset=offset, stages_exact=equal))
    return dict(run=observed.name, control=control.name, upper_bound="native router and shared branches plus combined MLP output",
                frozen_wires_exact=True, peer_wires_exact=causal["peer_wires_exact"], comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.stock, args.control, args.observed), indent=2))

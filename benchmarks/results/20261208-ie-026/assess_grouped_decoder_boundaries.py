"""Localize the earliest changed held-out decoder boundary after wire validation."""

import argparse
import json
from pathlib import Path
import re

from assess_grouped_projection_operands import assess as assess_projections
from qwen_r9700_lab.natural_telemetry import exact_native_id

STAGES = ("entry", "attention-input", "attention-output", "mlp-input", "mlp-output")
HC_STAGES = (*STAGES[:3], "mlp-hc-residual-in", "mlp-hc-injection-in", "mlp-hc-residual-out", *STAGES[3:])
HC_INTERNAL = ("hc-combine-norm", "hc-down", "hc-silu", "hc-up", "hc-gate-mix")
ORDER = [(layer, stage) for layer in range(4) for stage in STAGES]


def read_wave(records, rank, sequence, rows, offset, order=ORDER):
    owner = f"ie026-mhm-check-{sequence}"
    wave = [row for row in records if exact_native_id(row["request"], owner)]
    if [(row["layer"], row["stage"]) for row in wave] != order:
        raise ValueError(f"unexpected layer or stage sequence for {owner}")
    for row in wave:
        if (row["rank"], row["rows"], row["focal_start"]) != (rank, rows, offset):
            raise ValueError(f"unexpected row placement for {owner}")
        blocks = row["history"]
        if ([(block["start"], block["stop"]) for block in blocks] != [(0, 64), (64, 128)]
                or any(not re.fullmatch(r"[a-f0-9]{64}", block["sha256"]) for block in blocks)):
            raise ValueError(f"incomplete focal history for {owner}")
    return wave


def assess(control, observed, *, hc_inputs=False, hc_internal=False):
    stages = HC_STAGES if hc_inputs else STAGES
    order = [(layer, stage) for layer in range(4)
             for stage in ((*stages[:5], *HC_INTERNAL, *stages[5:]) if hc_internal and layer == 0 else stages)]
    projections = assess_projections(control, observed)
    compared = []
    for rank in (0, 1):
        file = observed / "capture" / f"heldout-boundary-rank{rank}.jsonl"
        records = [json.loads(line) for line in file.read_text().splitlines()]
        if len(records) != 3 * len(order):
            raise ValueError(f"unexpected trace size on rank {rank}")
        solo = read_wave(records, rank, 100, 128, 0, order)
        for sequence, offset in ((2, 0), (5, 128)):
            grouped = read_wave(records, rank, sequence, 256, offset, order)
            first = None
            for left, right in zip(solo, grouped, strict=True):
                if (left["dtype"], left["row_shape"]) != (right["dtype"], right["row_shape"]):
                    raise ValueError(f"layer {left['layer']} {left['stage']} descriptor changed")
                if first is None and left["history"] != right["history"]:
                    first = dict(layer=left["layer"], stage=left["stage"],
                                 changed_ranges=[[a["start"], a["stop"]]
                                                 for a, b in zip(left["history"], right["history"], strict=True)
                                                 if a != b])
            compared.append(dict(rank=rank, grouped_offset=offset, first_difference=first))
    return dict(run=observed.name, control=control.name, wires_exact=projections["wires_exact"],
                boundary_pairs=compared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("--hc-inputs", action="store_true")
    parser.add_argument("--hc-internal", action="store_true")
    args = parser.parse_args()
    if args.hc_internal and not args.hc_inputs:
        parser.error("--hc-internal requires --hc-inputs")
    print(json.dumps(assess(args.control, args.observed, hc_inputs=args.hc_inputs, hc_internal=args.hc_internal), indent=2))

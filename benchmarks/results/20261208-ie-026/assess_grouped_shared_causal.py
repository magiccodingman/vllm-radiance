"""Grade a sealed rank-local shared gate/up substitution on the held-out wire."""

import argparse
import json
from pathlib import Path

from assess_grouped_hc_down_causal import MODES, ORDER, assess as assess_causal, read_lines
from assess_grouped_moe_branches import REQUIRED, select
from assess_grouped_projection_operands import read_json
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(control, trial, reference, *, ple_bridge=False, ple_internal=False, trace_control=None, ple_reference=None):
    if trace_control is not None:
        if read_json(trace_control, "solo-serving") != read_json(trial, "solo-serving"):
            raise ValueError("the additional observer changed the solo response")
        prior, current = (read_json(path, "grouped-serving") for path in (trace_control, trial))
        if len(prior) != 6 or len(current) != 6 or any(
            any(a[key] != b[key] for key in ("mode", "focal_first", "focal", "peer"))
            for a, b in zip(prior, current, strict=True)
        ):
            raise ValueError("the additional observer changed a grouped response")
    order = list(ORDER)
    if ple_bridge:
        index = order.index((1, "attention-input"))
        internal = ("ple-token-ids", "ple-lookup", "ple-dequantized", "ple-kv-projection",
                    "ple-gate", "ple-conv-input", "ple-conv-residual-output") if ple_internal else ()
        order[index:index] = [(1, stage) for stage in ("ple-input", *internal, "ple-output")]
    report = assess_causal(control, trial, order=order)
    plan = json.loads(reference.read_text())
    if [rank["rank"] for rank in plan["ranks"]] != [0, 1]:
        raise ValueError("shared reference lacks both ranks")
    cases = [(100, 128, 0, mode) for mode in MODES] + [
        (i + 1, 256, 0 if i < 3 else 128, MODES[i % 3]) for i in range(6)
    ]
    report["shared_stages"] = []
    report["shared_substitutions"] = 0
    if ple_reference is not None:
        ple = json.loads(ple_reference.read_text())
        report["ple_substitutions"] = 0
    for rank in (0, 1):
        root = trial / "capture"
        applied = read_lines(root / f"heldout-shared-substitution-rank{rank}.jsonl")
        if len(applied) != len(cases):
            raise ValueError("missing or extra shared substitution receipts")
        for sequence, rows, offset, mode in cases:
            owner = f"ie026-mhm-{mode}-{sequence}"
            records = [x for x in applied if exact_native_id(x["request"], owner)]
            if len(records) != 1 or (records[0]["rows"], records[0]["offset"],
                                      records[0]["reference_sha256"], records[0]["peer_exact"]) != (
                rows, offset, plan["ranks"][rank]["exact_sha256"], True
            ):
                raise ValueError(f"shared reference did not apply cleanly for {owner} rank {rank}")
            report["shared_substitutions"] += 1
        if ple_reference is not None:
            applied_ple = read_lines(root / f"heldout-ple-reference-rank{rank}.jsonl")
            if len(applied_ple) != len(cases) or ple.get("frozen_wires_exact") is not True:
                raise ValueError("missing PLE substitutions or independent reference evidence")
            for sequence, rows, offset, mode in cases:
                owner = f"ie026-mhm-{mode}-{sequence}"
                matches = [record for record in applied_ple if exact_native_id(record["request"], owner)]
                if len(matches) != 1 or (matches[0]["rows"], matches[0]["offset"],
                                         matches[0]["reference_sha256"], matches[0]["peer_exact"]) != (
                    rows, offset, ple["exact_sha256"], True
                ):
                    raise ValueError(f"PLE substitution receipt changed for {owner} rank {rank}")
                report["ple_substitutions"] += 1
        records = read_lines(root / f"layer0-moe-rank-{rank}.jsonl")
        if len(records) != 3 * len(REQUIRED):
            raise ValueError("missing or extra shared branch receipts")
        solo = select(records, rank, 100, 128, 0)
        for sequence, offset in ((2, 0), (5, 128)):
            mixed = select(records, rank, sequence, 256, offset)
            stages = {}
            for left, right in zip(solo, mixed, strict=True):
                if any(left[k] != right[k] for k in ("stage", "dtype", "row_shape")):
                    raise ValueError("shared branch descriptor changed")
                stage = ("stock-gate-up-before-substitution"
                         if left["stage"] == "shared-gate_up_proj" else left["stage"])
                stages[stage] = left["history"] == right["history"]
            report["shared_stages"].append(dict(rank=rank, offset=offset, stages_exact=stages))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "trial", "reference"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--ple-bridge", action="store_true")
    parser.add_argument("--trace-control", type=Path)
    parser.add_argument("--ple-internal", action="store_true")
    parser.add_argument("--ple-reference", type=Path)
    args = parser.parse_args()
    if args.ple_internal and not args.ple_bridge:
        parser.error("--ple-internal requires --ple-bridge")
    print(json.dumps(assess(args.control, args.trial, args.reference, ple_bridge=args.ple_bridge, ple_internal=args.ple_internal, trace_control=args.trace_control, ple_reference=args.ple_reference), indent=2))

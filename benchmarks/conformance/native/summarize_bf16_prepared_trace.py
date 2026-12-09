"""Summarize bounded rocprofv3 prepared BF16 traces without host metadata."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def fixture(directory):
    return json.loads((directory / "fixture.jsonl").read_text())


def summarize(root, family, mode):
    traced = root / f"profile-{family}-{mode}-trace"
    plain = root / f"profile-{family}-{mode}-plain"
    metadata = fixture(traced)
    if fixture(plain) != metadata:
        raise ValueError(f"{mode}: traced and untraced fixture evidence differs")
    paths = list(traced.rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise ValueError(f"{mode}: expected one raw dispatch trace")
    with paths[0].open(newline="") as fd:
        dispatches = list(csv.DictReader(fd))
    stages = {}
    names = ("pack_rows", "digit_center", "eval_certificate",
             "sparse_center_correction" if mode == "sparse" else "sparse_exact")
    for name in names:
        subset = [r for r in dispatches if r["Kernel_Name"] == name]
        expected = metadata["repeat_count"] + (2 if name == "pack_rows" else 1)
        if len(subset) != expected:
            raise ValueError(f"{mode}/{name}: expected {expected} dispatches, found {len(subset)}")
        subset = subset[-metadata["repeat_count"]:]
        duration = [int(r["End_Timestamp"]) - int(r["Start_Timestamp"]) for r in subset]
        stages[name] = dict(durations_ns=duration, median_ns=median(duration),
                            lds_bytes=sorted({int(r["LDS_Block_Size"]) for r in subset}),
                            scratch_bytes=sorted({int(r["Scratch_Size"]) for r in subset}),
                            vgpr_count=sorted({int(r["VGPR_Count"]) for r in subset}))
    hot_total = sum(r["median_ns"] for r in stages.values())
    return dict(fixture=metadata, four_stage_median_sum_ns=hot_total, stages=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    args = parser.parse_args()
    result = [summarize(args.trace_root, args.family, mode) for mode in ("staged", "sparse", "compact")]
    if len({entry["fixture"]["sha256"] for entry in result}) != 1:
        raise ValueError("prepared research routes did not preserve the same output hash")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

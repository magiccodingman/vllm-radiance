"""Compare layer-0 entry and attention-input fingerprints by rank and geometry."""

import argparse
from collections import Counter
import json
from pathlib import Path

from assess_layer2_recurrence_state import compare_history


OUTER_STAGES = ("entry", "attention-input")
MIX_STAGES = ("hc-normalized", "hc-down", "hc-silu", "hc-up")


def assess_rank(path, rank, stages=OUTER_STAGES, *, span=2049):
    geometries = (2164, 2168, 2292)
    records = {(rows, stage): [] for rows in geometries for stage in stages}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["layer"] == 0 and row["stage"] in stages:
            if row["rank"] != rank:
                raise ValueError("layer-0 receipt has wrong rank")
            records[row["rows"], row["stage"]].append(row)
    counts = {rows: len(records[rows, stages[0]]) for rows in geometries}
    if (counts[2164] < 3 or sum(counts.values()) != 6
            or any(len(records[rows, stage]) != count
                   for rows, count in counts.items() for stage in stages)):
        raise ValueError(f"incomplete layer-0 witness set: {counts}")
    result = {"solo_count": 3, "mixed_witnesses_by_geometry": {}}
    for rows in geometries:
        mixed_start = 3 if rows == 2164 else 0
        result["mixed_witnesses_by_geometry"][rows] = counts[rows] - mixed_start
        result[rows] = {}
        for stage in stages:
            counters = Counter()
            for solo in records[2164, stage][:3]:
                for mixed in records[rows, stage][mixed_start:]:
                    changed = compare_history(solo, mixed, span=span)
                    if changed:
                        start, stop = changed[0]
                        counters[f"first:{start}-{stop}"] += 1
                    else:
                        counters["exact"] += 1
            result[rows][stage] = counters
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--attention-mix", action="store_true")
    parser.add_argument("--span", type=int, choices=(2049, 2164), default=2049)
    args = parser.parse_args()
    stages = MIX_STAGES if args.attention_mix else OUTER_STAGES
    prefix = "attention-mix" if args.attention_mix else "mixed-boundary"
    report = {
        rank: assess_rank(args.observations / f"{prefix}-rank-{rank}.jsonl", rank, stages, span=args.span)
        for rank in (0, 1)
    }
    print(json.dumps(report, indent=2))

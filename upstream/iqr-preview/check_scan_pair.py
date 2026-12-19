"""Verify paired TP1 scan receipts before comparing their timings."""

import json
import statistics
import sys
from pathlib import Path


def load(path):
    rows = [
        json.loads(line[5:])
        for line in Path(path).read_text().splitlines()
        if line.startswith("SCAN ")
    ]
    if [r["length"] for r in rows] != [512, 2048, 4096]:
        raise ValueError("incomplete geometry sweep")
    return rows


def compare(a, b):
    for field in ("length", "kernel", "input", "output", "final"):
        if a[field] != b[field]:
            raise ValueError(f"{field} mismatch at {a['length']}")
    for row in (a, b):
        if len(row["us"]) != 3 or not all(0 < t < 1e6 for t in row["us"]):
            raise ValueError("invalid event timings")
    x, y = [statistics.median(row["us"]) for row in (a, b)]
    return {
        "length": a["length"],
        "baseline_us": x,
        "candidate_us": y,
        "latency_change_pct": 100 * (y / x - 1),
    }


if __name__ == "__main__":
    baseline, candidate = map(load, sys.argv[1:])
    print(
        json.dumps(
            [compare(a, b) for a, b in zip(baseline, candidate, strict=True)], indent=2
        )
    )

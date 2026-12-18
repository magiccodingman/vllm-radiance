"""Fail on any changed natural output, within or across both execution modes."""
from itertools import product
import json
from pathlib import Path
import sys

from summarize_order import assess, panel, check


def compare(target, candidate):
    report = {"target": assess(target), "candidate": assess(candidate)}
    comparisons = []
    for role, solo in (("peer", "peeronly"), ("focal", "solo")):
        cross = {}
        for mode in (solo, "grouped", "first", "second"):
            a, b = [panel(root / "parameter", mode, role) for root in (target, candidate)]
            cross[mode] = check(product(a, b))
        report[role + "_cross"] = cross
        comparisons.extend(cross.values())
        for arm in ("target", "candidate"):
            comparisons.extend(report[arm][role].values())
    report["passed"] = all(0 < group["pairs"] == group["exact"] for group in comparisons)
    return report


if __name__ == "__main__":
    target, candidate = map(Path, sys.argv[1:])
    report = compare(target, candidate)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not report["passed"]))

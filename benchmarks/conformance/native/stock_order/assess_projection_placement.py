"""Validate custody and classify arithmetic independently of placement stability."""
import argparse
import json
import math
from pathlib import Path

GRAPH_CHECKS = {"initial_exact", "changed_exact", "changed_eager_exact", "restored_exact"}
IDENTITY = ("layer", "order")
DIGESTS = ("weight_sha256", "input_sha256", "reference_sha256",
           "frozen_stock_sha256", "repacked_stock_sha256")


def graph_exact(graph):
    return set(graph) == GRAPH_CHECKS and all(graph[key] is True for key in GRAPH_CHECKS)


def words(pair, upper):
    if len(pair) != 2 or any(type(count) is not int or not 0 <= count <= upper for count in pair):
        raise ValueError("invalid placement mismatch count")
    return tuple(pair)


def assess(baseline, trial):
    """Match observations against the frozen panel before interpreting alternatives."""
    geometry = baseline["geometry"]
    if trial["geometry"] != geometry or set(trial["devices"]) != set(baseline["devices"]):
        raise ValueError("device or geometry drift")
    if geometry["M"] <= 0 or geometry["M"] % 2 or geometry["N"] <= 0:
        raise ValueError("invalid two-owner descriptor")
    upper = geometry["M"] // 2 * geometry["N"]
    cells = []
    candidate_names = None
    for device, previous in baseline["devices"].items():
        current = trial["devices"][device]
        expected = {tuple(row[key] for key in IDENTITY): row for row in previous}
        observed = {tuple(row[key] for key in IDENTITY): row for row in current}
        if not expected or len(expected) != len(previous) or len(observed) != len(current) or expected.keys() != observed.keys():
            raise ValueError(f"incomplete or duplicate cells for {device}")
        for identity, prior in expected.items():
            row = observed[identity]
            if any(row[key] != prior[key] for key in DIGESTS):
                raise ValueError(f"operand, reference or stock drift in {device} {identity}")
            stock = words(row["stock_placement_differences"], upper)
            if stock != words(prior["stock_placement_differences"], upper) or not any(stock):
                raise ValueError(f"frozen placement contradiction missing in {device} {identity}")
            if row["candidate_independent_exact"] is not True or not graph_exact(row["graph"]):
                raise ValueError(f"independent reference control failed in {device} {identity}")
            variants = row["variants"]
            if candidate_names is None:
                candidate_names = set(variants)
            if not variants or set(variants) != candidate_names:
                raise ValueError("inconsistent candidate coverage")
            for name, candidate in variants.items():
                original = words(candidate["reference_differences"], upper)
                repacked = words(candidate["swapped_reference_differences"], upper)
                placement = words(candidate["placement_differences"], upper)
                timing = candidate["operation_ms"]
                if not math.isfinite(timing) or timing <= 0:
                    raise ValueError("invalid operation timing")
                cells.append(dict(device=device, layer=identity[0], order=identity[1], candidate=name,
                                  invariant=not any(placement), reference_exact=not any(original) and not any(repacked),
                                  graph_exact=graph_exact(candidate["graph"]),
                                  single_row_exact=candidate["single_row_exact"] is True,
                                  original_differences=sum(original), repacked_differences=sum(repacked),
                                  placement_differences=sum(placement), operation_ms=timing))
    if not cells:
        raise ValueError("empty placement panel")
    verdict = {}
    for name in sorted(candidate_names):
        rows = [cell for cell in cells if cell["candidate"] == name]
        verdict[name] = {key: all(row[key] for row in rows)
                         for key in ("invariant", "reference_exact", "graph_exact", "single_row_exact")}
        verdict[name]["passed"] = all(verdict[name].values())
    return {"geometry": geometry, "verdict": verdict, "cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--require-exact")
    args = parser.parse_args()
    result = assess(*(json.loads(path.read_text()) for path in (args.baseline, args.trial)))
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_exact and not result["verdict"].get(args.require_exact, {}).get("passed"):
        raise SystemExit(1)

"""Assess paired rank-local canonical Q receipts against both independent references."""

import argparse
import json
from math import isfinite
from pathlib import Path

from qwen_r9700_lab.diagnostic_contract import DiagnosticError, require_sha
from qwen_r9700_lab.invariance_screen import Case, StockObservation, classify_stock


def assess(root):
    results = []
    placements = (94, 108, 1502, 1516)
    for rank in (0, 1):
        path = root / f"ie025-canonical-q-rank{rank}.jsonl"
        frames = [json.loads(line) for line in path.read_text().splitlines()]
        for packed, frame in zip((2846, 2846, 2853), frames, strict=True):
            if frame["position"] != 10974 or frame["rank"] != rank:
                raise DiagnosticError("unexpected canonical Q witness identity")
            for key in ("input_sha256", "weight_sha256", "one_sha256", "fp64_bf16_sha256"):
                require_sha(frame[key])
            cases = [Case(1, 0), *(Case(packed, row) for row in placements)]
            data = frame["observations"]
            if [Case(item["rows"], item["owner"]) for item in data] != cases:
                raise DiagnosticError("canonical Q geometry panel does not match")
            for observation in data:
                require_sha(observation["output_sha256"])
            stock = classify_stock(
                StockObservation(Case(item["rows"], item["owner"]), frame["input_sha256"],
                                 item["stock_sha256"])
                for item in data if item["rows"] != 1
            )
            canonical = frame["fp64_bf16_sha256"]
            matches = [item["output_sha256"] == canonical == frame["one_sha256"]
                       and item["versus_one"] == item["versus_fp64_bf16"] == 0 for item in data]
            errors = [item["relative_l2"] for item in data]
            if any(type(error) not in (int, float) or not isfinite(error) or error < 0
                   for error in errors):
                raise DiagnosticError("invalid independent FP64 error metric")
            results.append(dict(
                rank=rank, packed=packed, stock=stock, cases=len(data),
                exact_geometry_invariance=len({item["output_sha256"] for item in data}) == 1,
                exact_one_and_rounded_fp64=all(matches), worst_rel_l2=max(errors),
                canonical_differs_from_stock_cases=sum(
                    item["output_sha256"] != item["stock_sha256"] for item in data),
            ))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.captures), indent=2))

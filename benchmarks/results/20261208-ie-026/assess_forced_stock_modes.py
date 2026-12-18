"""Summarize exact raw-logit comparisons across admitted matched-history arms."""

import argparse
from itertools import combinations
import json
from pathlib import Path


def compare(reports):
    required = ("target-only", "dflash", "mtp")
    modes = {report["mode"]: report for report in reports}
    order = required + tuple(mode for mode in ("mtp1", "mtp0") if mode in modes)
    if len(reports) != len(order) or set(modes) != set(order):
        raise ValueError("Expected the stock modes and at most one report per optional MTP control")
    control = modes["target-only"]
    if control["committed"] < 2 or not control["rows"]:
        raise ValueError("Expected a multi-token matched history")
    first = control["rows"][0]["position"]
    positions = list(range(first, first + control["committed"]))
    for mode, report in modes.items():
        rows = report["rows"]
        if (
            report["history_sha256"] != control["history_sha256"]
            or report["committed"] != len(positions)
            or [row["position"] for row in rows] != positions
        ):
            raise ValueError(f"{mode} has a different history or incomplete coverage")
        widths = [row["native_rows_for_request"] for row in rows]
        expected_width = {"target-only": 1, "mtp1": 2, "mtp0": 1, "dflash": 4, "mtp": 4}[mode]
        if any(width < 1 for width in widths) or max(widths) != expected_width:
            raise ValueError(f"{mode} did not exercise the required native verification geometry")

    comparisons = []
    for a, b in combinations(order, 2):
        rows_a, rows_b = modes[a]["rows"], modes[b]["rows"]
        mismatches = [
            x["position"] for x, y in zip(rows_a, rows_b, strict=True)
            if (x["dtype"], x["sha256"]) != (y["dtype"], y["sha256"])
        ]
        comparisons.append(dict(
            modes=[a, b],
            compared=len(positions),
            exact=len(positions) - len(mismatches),
            differing_positions=mismatches,
            first_difference=mismatches[0] if mismatches else None,
        ))
    return dict(history_sha256=control["history_sha256"], comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(path.read_text()) for path in args.reports]), indent=2))

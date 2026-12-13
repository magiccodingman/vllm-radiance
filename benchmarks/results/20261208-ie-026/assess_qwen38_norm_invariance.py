"""Check held-out fused normalization replay evidence without GPU dependencies."""

import json
from pathlib import Path
import sys


def validate(receipt):
    captures = receipt["capture_assessment"]["observations"]
    replays = receipt["isolated_replay"]
    if sorted(row["rank"] for row in captures) != [0, 1] or sorted(
        row["rank"] for row in replays
    ) != [0, 1]:
        raise ValueError("expected one capture and one replay per rank")
    by_rank = {row["rank"]: row for row in captures}
    for row in replays:
        capture = by_rank[row["rank"]]
        if not capture["operands_exact"] or capture["differences"] != {"normalized": 1, "added": 0}:
            raise ValueError("stock captured witness changed")
        candidates = row["candidates"]
        for key in ("stock", "explicit_fp64", "fixed_row_fp64", "rounded_residual_negative"):
            cells = candidates[key]
            if [(cell["rows"], cell["focal"]) for cell in cells] != [(1, 0), (4, 0), (4, 3), (8, 2)]:
                raise ValueError(f"{key}: missing geometry or wrong focal placement")
        if [cell["focal_vs_serial"] for cell in candidates["stock"]] != [0, 1, 1, 1]:
            raise ValueError("installed stock did not reproduce the batch-dependent witness")
        for key in ("explicit_fp64", "fixed_row_fp64"):
            if any(
                cell[field] != 0 for cell in candidates[key]
                for field in ("focal_vs_serial", "panel_vs_fp64", "residual_vs_fp64")
            ):
                raise ValueError(f"{key}: full-panel or focal mismatch")
        if any(cell["focal_vs_serial"] <= 0 for cell in candidates["rounded_residual_negative"]):
            raise ValueError("rounded-residual negative control lost sensitivity")


if __name__ == "__main__":
    validate(json.loads(Path(sys.argv[1]).read_text()))

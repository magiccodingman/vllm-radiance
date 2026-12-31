"""Report mean relative RMS percentages, never token-level KL."""

import json
import math
import statistics
from pathlib import Path


def report(path):
    rows = json.loads(path.read_text())
    protected = {(36, 17), (39, 200)}
    assert (
        len(rows) == 288
        and len(
            {(r["kind"], r["gate"], r["down"], r["layer"], r["expert"]) for r in rows}
        )
        == 288
    )
    print("Gate Down Source Gate% Pooled% Individual% Extra% Total% Wins/10")
    for gate in ("u4-1.12", "u3-1.08", "u4-1.06", "u4-1.18"):
        for down in ("w4nl-0", "u4-1.12"):
            for kind in ("bf", "ptq", "qad"):
                s = [
                    r
                    for r in rows
                    if r["kind"] == kind
                    and r["gate"] == gate
                    and r["down"] == down
                    and (r["layer"], r["expert"]) not in protected
                ]
                assert len(s) == 10
                fields = [
                    "gate_rel",
                    "pooled_on_own",
                    "individual_on_own",
                    "extra_own",
                    "total_own",
                ]
                assert all(math.isfinite(r[f]) and r[f] >= 0 for f in fields for r in s)
                print(
                    gate,
                    down,
                    kind,
                    *[f"{100 * statistics.mean(r[f] for r in s):.3f}" for f in fields],
                    sum(r["individual_on_own"] < r["pooled_on_own"] for r in s),
                )


if __name__ == "__main__":
    report(Path("panel.json"))

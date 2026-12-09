"""Check every descriptor/rank/shape cell before reporting timing."""
import json
from pathlib import Path
import sys


SITES = ("layer3-mlp", "layer4-attention")
LABELS = ("solo-trace", "mixed-oracle-trace")


def gate(rows):
    index = {(r["site"], r["label"], r["rank"]): r for r in rows}
    expected = {(site, label, rank) for site in SITES for label in LABELS for rank in (0, 1)}
    if set(index) != expected or len(rows) != len(expected):
        return False
    for ident, row in index.items():
        site, label, rank = ident
        shape = [1 if label == "solo-trace" else 1418, 8192]
        if row["shape"] != shape or not row["passed"] or row["focal_misses"]:
            return False
        if row["stock_sha256"] != row["trial_sha256"] or row["stock_sha256"] != index[(site, "solo-trace", rank)]["stock_sha256"]:
            return False
    return True


if __name__ == "__main__":
    run = Path(sys.argv[1])
    rows = [json.loads(p.read_text()) for p in sorted((run / "target/captures").glob("ie017-*.json"))]
    exits = {p.stem: int(p.read_text()) for p in (run / "target").glob("*.exit")}
    print(json.dumps({"rows": rows, "driver_exits": exits, "isolated_gate": gate(rows)}, indent=2))

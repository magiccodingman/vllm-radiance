"""Validate observer fidelity and locate the first unmatched GDN stage."""
import json
from pathlib import Path
import sys

from assess_focal import compare, stages
from assess_integration import collect, load_rows, peer

LABELS = ("solo-stock-trace", "mixed-stock-trace", "solo-candidate0-trace",
          "mixed-candidate0-trace", "solo-combined0-trace", "mixed-combined0-trace")


def frozen(root):
    names = ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")
    raw = [load_rows(root / "evidence" / name) for name in names]
    return {label: (collect(root, label, raw),
                    peer(root, label, raw) if label.startswith("mixed-") else None)
            for label in LABELS}


def main(run, prior):
    root = run / "target"
    receipts, controls = frozen(root), frozen(prior / "target")
    fidelity = {label: receipts[label] == controls[label] for label in LABELS}
    if not all(fidelity.values()):
        raise ValueError(f"follow-on observer changed exact witness: {fidelity}")
    result = {}
    solo, mixed = LABELS[-2:]
    for rank in range(2):
        rows = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
        observed = [x for x in rows if x["boundary"].startswith("followon-")]
        observed = compare(stages(observed, solo), stages(observed, mixed))
        if len(observed["matches"]) < 10:
            raise ValueError("follow-on observer missed expected stage coverage")
        result[rank] = observed
    return {"observer_fidelity": fidelity, "ranks": result}


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

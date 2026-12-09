"""Use frozen prefill/history and a marked single decode step as causal controls."""
import json
from pathlib import Path
import sys

from assess_integration import collect, controls, load_rows, peer


def stages(rows, label):
    found = [row for row in rows if row["label"] == label]
    return [(r.get("layer"), r["boundary"], r["sha256"]) for r in found]


def compare(a, b):
    ak = [r[:2] for r in a]
    bk = [r[:2] for r in b]
    # Some GDN paths omit specific hooks. Compare shared chronological sites
    # and retain the coverage differences as evidence.
    shared = set(ak) & set(bk)
    a = [r for r in a if r[:2] in shared]
    b = [r for r in b if r[:2] in shared]
    if not a or [r[:2] for r in a] != [r[:2] for r in b]:
        raise ValueError("unmatched observed stage order")
    return {"matches": [{"stage": x[:2], "exact": x[2] == y[2]}
                         for x, y in zip(a, b, strict=True)],
            "only_solo": [r for r in ak if r not in shared],
            "only_mixed": [r for r in bk if r not in shared]}


def main(run, original):
    root = run / "target"
    labels = ("solo-stock-trace", "mixed-stock-trace",
              "solo-candidate0-trace", "mixed-candidate0-trace",
              "solo-candidate1-trace", "mixed-candidate1-trace")
    raw = [load_rows(root / "evidence" / n) for n in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    traces = {label: collect(root, label, raw) for label in labels}
    stock = json.loads(original.read_text())["traces"]
    baseline = {label: traces[label] == stock["target-" + label.split("-")[0]][0] for label in labels[:2]}
    both = ("solo-candidate0-trace", "mixed-candidate0-trace")
    result = {"stock_fidelity": baseline,
              "candidate_repeatability": [traces[k] == traces[k.replace("0", "1")] for k in both],
              "timestamp_candidate_vs_stock_solo": controls(traces[labels[0]], traces[both[1]]),
              "timestamp_candidate_solo_vs_mixed": controls(*(traces[k] for k in both)),
              "key_mixed_positions": {k: peer(root, k, raw) for k in ("mixed-stock-trace", both[1])},
              "ranks": {}}
    for rank in range(2):
        a = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
        gdn_path = root / "captures" / f"ie017-gdn-rank{rank}.jsonl"
        gdn = load_rows(gdn_path) if gdn_path.exists() else []
        factual = compare(*(stages(a, label) for label in both))
        factual["mixed_dispatch"] = [r["dispatch"] for r in a if r["label"] == both[1]][-1]
        result["ranks"][str(rank)] = {"model": factual,
                    "gdn": compare(*(stages(gdn, label) for label in both)) if gdn else None,
                    "gdn_stock_vs_candidate_solo": compare(*(stages(gdn, label) for label in (labels[0], both[0]))) if gdn else None,
                    "gdn_stock_vs_candidate_mixed": compare(*(stages(gdn, label) for label in (labels[1], both[1]))) if gdn else None}
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

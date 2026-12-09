"""Check prior causal trace fidelity before attributing layer-4 differences."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-oracle-008"))
from assess_oracle import MODE, main as assess_oracle, load_rows, exact_native_id

INPUTS = ("residual", "preceding-layer-output", "injection")


def compare(a, b):
    def keys(records):
        return [(x["boundary"], x["position"], x["token"], x["rank"]) for x in records]
    if not a or keys(a) != keys(b):
        raise ValueError("wrong HC4 stage order or native coordinate")
    names = [x["boundary"] for x in a if "sha256" in x]
    if len(names) != len(set(names)) or not set((*INPUTS, "result-attention-input")).issubset(names):
        raise ValueError("HC4 operands, attention input, or unique coverage missing")
    return [{"boundary": x["boundary"], "exact": x["sha256"] == y["sha256"],
             "solo": x["sha256"], "mixed": y["sha256"]}
            for x, y in zip(a, b, strict=True) if "sha256" in x]


def main(run, original_baseline, oracle_baseline):
    previous = json.loads(oracle_baseline.read_text())
    current = assess_oracle(run, original_baseline)
    if current != previous:
        raise ValueError("observer changed frozen causal assessment")
    result = {"previous_causal_assessment_exact": True, "ranks": {}}
    target = run / "target"
    for rank in range(2):
        rows = load_rows(target / "captures" / f"hc-rank{rank}.jsonl")
        views = {}
        for label in MODE:
            receipt = json.loads((target / f"{label}.json").read_text())
            owner = "ie004-" + receipt[-1]["key"]
            views[label] = [
                {**{k: v for k, v in row.items() if k != "request"},
                 "boundary": row["boundary"].removeprefix("hc4:")}
                for row in rows if row["label"] == label and row["boundary"].startswith("hc4:")
                and exact_native_id(row["request"], owner) and row["position"] == 12298
            ]
        matches = compare(views["mixed-trace"], views["mixed-noop-trace"])
        if not all(x["exact"] for x in matches):
            raise ValueError("no-op perturbation changed layer-4 HC")
        selected = ("solo-trace", "mixed-oracle-trace")
        result["ranks"][str(rank)] = {
            "noop_exact": len(matches),
            "dispatch": {label: [r for r in views[label] if "route" in r] for label in MODE},
            "solo_vs_oracle": compare(*(views[k] for k in selected)),
            "solo_vs_original_mixed": compare(views["solo-trace"], views["mixed-trace"]),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

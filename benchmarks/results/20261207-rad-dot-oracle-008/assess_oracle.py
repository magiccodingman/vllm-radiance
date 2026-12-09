"""Gate the one-row substitution on frozen controls and both ranks."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-tstamp-003"))
from assess_timestamp import collect, controls, load_rows
from qwen_r9700_lab.natural_telemetry import exact_native_id

MODE = ("solo-trace", "mixed-trace", "mixed-noop-trace", "mixed-oracle-trace")
LABELS = ("solo-0", "solo-1", "mixed-0", "mixed-1", *MODE)


def compare_boundaries(a, b):
    keys = lambda trace: [(x["layer"], x["boundary"], x["token"]) for x in trace]
    left, right = keys(a), keys(b)
    if not left or left != right:
        raise ValueError("unmatched ordered downstream coverage")
    return [{"layer": x["layer"], "boundary": x["boundary"],
             "exact": x["sha256"] == y["sha256"],
             "reference": x["sha256"], "trial": y["sha256"]}
            for x, y in zip(a, b, strict=True)]


def main(run, prior):
    root = run / "target"
    raw = [load_rows(root / "evidence" / n) for n in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    cases, owners = {}, {}
    base = json.loads(prior.read_text())["traces"]
    for label in LABELS:
        if (root / f"{label}.exit").read_text().strip() != "0":
            raise ValueError(f"driver did not finish: {label}")
        owner = json.loads((root / f"{label}.json").read_text())[-1]["key"]
        owners[label] = "ie004-" + owner
        cases[label] = collect(root, label, raw)
    frozen = {label: cases[label] == base["target-" + label.split("-")[0]][int(label.endswith("-1"))]
              for label in LABELS if label != "mixed-oracle-trace"}
    if not all(frozen.values()):
        return {"frozen": frozen}
    solo, stock, _, oracle = [cases[m] for m in MODE]
    if [r["steps"] for r in oracle["rows"]] != [r["steps"] for r in stock["rows"]] or oracle["wire"] != stock["wire"]:
        raise ValueError("intervention changed native geometry or wire")
    report = {"frozen": frozen, "logits_vs_frozen_solo": controls(solo, oracle),
              "logits_vs_frozen_mixed": controls(stock, oracle), "ranks": {}}
    for rank in range(2):
        records = load_rows(root / "captures" / f"downstream-rank{rank}.jsonl")
        hc = load_rows(root / "captures" / f"hc-rank{rank}.jsonl")
        views = {}
        receipts = {}
        for label in MODE:
            first, = [x for x in hc if x["label"] == label and x["boundary"] == "result-mlp-input"]
            first = {**first, "layer": 3, "boundary": "mlp-input", "owner": first["request"]}
            views[label] = [first, *[x for x in records if x["label"] == label]]
            if not all(exact_native_id(x["owner"], owners[label]) and x["position"] == 12298
                       for x in views[label]):
                raise ValueError("unmatched trace owner or position")
            receipts[label] = json.loads((root / "captures" / f"{label}-replay-rank{rank}.json").read_text())
        control = compare_boundaries(views["mixed-trace"], views["mixed-noop-trace"])
        if not all(x["exact"] for x in control):
            raise ValueError("no-op changed downstream digests")
        solo_hash = receipts["solo-trace"]["native"]["sha256"]
        mixed_hash = receipts["mixed-trace"]["native"]["sha256"]
        if solo_hash == mixed_hash or receipts["mixed-oracle-trace"]["output_sha256"] != solo_hash or receipts["mixed-noop-trace"]["output_sha256"] != mixed_hash:
            raise ValueError("incorrect replacement")
        report["ranks"][str(rank)] = {
            "projection": {k: v["output_sha256"] for k, v in receipts.items()},
            "noop_exact": len(control),
            "vs_solo": compare_boundaries(views["solo-trace"], views["mixed-oracle-trace"]),
            "vs_mixed": compare_boundaries(views["mixed-trace"], views["mixed-oracle-trace"]),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

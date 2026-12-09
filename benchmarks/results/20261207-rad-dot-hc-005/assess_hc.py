"""Verify frozen case fidelity and compare passive HC operand/stage digests."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent /
                       "20261207-rad-dot-tstamp-003"))
from assess_timestamp import collect, load_rows
from qwen_r9700_lab.natural_telemetry import exact_native_id

LABELS = ("mixed-0", "solo-0", "solo-trace", "mixed-trace", "mixed-1", "solo-1")
OPERANDS = ("residual", "attention", "injection")


def compare(solo, mixed):
    if not solo or not mixed:
        raise ValueError("missing native HC trace")
    a, b = [(r["rank"], r["position"], r["token"]) for r in (solo[0], mixed[0])]
    if a != b:
        raise ValueError("mismatched rank, position or forced token")
    indices = [{r["boundary"]: r for r in records} for records in (solo, mixed)]
    if any(len(i) != len(records) for i, records in zip(indices, (solo, mixed))):
        raise ValueError("duplicate native HC boundary")
    left, right = indices
    shared = [name for name in left if name in right and "sha256" in left[name] and "sha256" in right[name]]
    if shared != [name for name in right if name in shared]:
        raise ValueError("shared HC boundary order differs")
    if not all(k in shared for k in (*OPERANDS, "result-mlp-input")):
        raise ValueError("missing operand or output")
    return {
        "dispatch": [left["dispatch"], right["dispatch"]],
        "unmatched_boundaries": [list(left.keys() - right.keys()), list(right.keys() - left.keys())],
        "measurements": [{ "boundary": k, "exact": left[k]["sha256"] == right[k]["sha256"],
                          "solo": left[k], "mixed": right[k]} for k in shared],
    }


def main(run, prior):
    root = run / "target"
    raw = [load_rows(root / "evidence" / n) for n in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    cases, owners = {}, {}
    for label in LABELS:
        if (root / f"{label}.exit").read_text().strip() != "0":
            raise ValueError(f"{label} did not finish successfully")
        receipt = json.loads((root / f"{label}.json").read_text())
        owners[label] = "ie004-" + receipt[-1]["key"]
        cases[label] = collect(root, label, raw)
    reference = json.loads(prior.read_text())["traces"]
    fidelity = {label: case == reference["target-" + label.split("-")[0]][int(label.endswith("-1"))]
                for label, case in cases.items()}
    if not all(fidelity.values()):
        return {"fidelity": fidelity}
    report = {"fidelity": fidelity, "focal_receipts": {k: v["rows"][2] for k, v in cases.items()},
              "ranks": {}}
    for rank in range(2):
        captured = load_rows(root / "captures" / f"hc-rank{rank}.jsonl")
        arms = []
        for label in ("solo-trace", "mixed-trace"):
            rows = []
            for line in captured:
                if line["label"] != label:
                    continue
                if not exact_native_id(line["request"], owners[label]) or line["position"] != 12298:
                    raise ValueError("HC record is outside the authenticated owner/position")
                if line["boundary"] in OPERANDS:
                    operand = root / "captures" / f'{label}-rank{rank}-{line["boundary"]}.bin'
                    if sha256(operand.read_bytes()).hexdigest() != line["sha256"]:
                        raise ValueError("operand custody digest mismatch")
                rows.append({k: v for k, v in line.items() if k != "request"})
            arms.append(rows)
        report["ranks"][str(rank)] = compare(*arms)
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))

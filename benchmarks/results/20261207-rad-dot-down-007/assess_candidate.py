"""Keep the frozen replay, isolated candidate and serving checks separate."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for directory in ("20261207-rad-dot-gemm-006", "20261207-rad-dot-tstamp-003"):
    sys.path.insert(0, str(HERE.parent / directory))
from assess_replay import main as replay
from assess_timestamp import collect, controls, load_rows


def gate(report):
    ranks = report["ranks"]
    if not all(report["fidelity"].values()) or set(ranks) != {"0", "1"}:
        return False
    for rank in ranks.values():
        if not rank["reproduced_delta"]:
            return False
        a, b = rank["arms"]
        arms = [r["candidate"] for r in (a, b)]
        if not all(c["matches_fixed_one"] for c in arms):
            return False
        if not (arms[0]["fixed"]["sha256"] == arms[1]["fixed"]["sha256"] == a["native"]["sha256"]):
            return False
    return True


def panel(run, baseline):
    root = run / "target"
    raw = [load_rows(root / "evidence" / n) for n in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    ref = json.loads(baseline.read_text())["traces"]["target-solo"][0]
    arms = {}
    for mode in ("solo", "mixed"):
        for i in range(2):
            label = f"{mode}-candidate-{i}"
            if (root / f"{label}.exit").read_text().strip() != "0":
                raise ValueError(f"failed candidate driver: {label}")
            result = collect(root, label, raw)
            focal = result["rows"][2]["steps"]
            expected = [["timestamp", 12298, 1, 0]]
            if mode == "mixed":
                expected.append(["key", 10880, 1417, 0])
            if focal != [expected] or result["wire"] != ref["wire"]:
                raise ValueError(f"candidate changed witness geometry or wire: {label}")
            arms[label] = {"receipt": result, "relative_to_frozen_solo": controls(ref, result)}
    return arms


if __name__ == "__main__":
    stage, run, baseline = sys.argv[1:]
    if stage == "replay":
        receipt = replay(Path(run), Path(baseline))
        receipt["isolated_gate"] = gate(receipt)
    elif stage == "panel":
        receipt = panel(Path(run), Path(baseline))
    else:
        raise ValueError(stage)
    print(json.dumps(receipt, indent=2))

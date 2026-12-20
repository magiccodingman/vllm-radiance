"""Summarize exact output checks even if a failed witness aborts its request."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hcfamily-010"))
from assess_family import main as assess_family


def gate(records):
    expected = {(s, m, r) for s in ("layer3-mlp", "layer4-attention")
                for m in (1, 1418) for r in (0, 1)}
    actual = {(a["site"], a["m"], a["rank"]): a for a in records}
    if len(records) != 8 or actual.keys() != expected:
        return False
    for (s, m, r), a in actual.items():
        if not a["passed"] or a["focal"]["changed"]:
            return False
        if a["focal"]["candidate_sha256"] != actual[(s, 1, r)]["focal"]["candidate_sha256"]:
            return False
        if s == "layer4-attention" and m == 1418:
            h = a["held_out"]
            if h is None or any(h[k]["changed"] for k in ("batched_vs_stock", "candidate_solo_vs_stock")):
                return False
    return True


def main(run, timestamp, oracle, hc4, family):
    target = run / "target"
    files = sorted((target / "captures").glob("candidate-*-rank*.json"))
    records = [json.loads(f.read_text()) for f in files]
    exits = {f.stem: int(f.read_text()) for f in target.glob("*.exit")}
    previous_exact = False
    if len(exits) == 8 and not any(exits.values()):
        previous_exact = assess_family(run, timestamp, oracle, hc4) == json.loads(family.read_text())
    return {"records": records, "driver_exits": exits, "prior_family_assessment_exact": previous_exact,
            "candidate_matrix_passed": gate(records) and previous_exact}


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hc4-009"))
from assess_hc4 import main as assess_hc4

ARMS = ("solo-trace", "mixed-oracle-trace")


def verify_site(solo, mixed, rank):
    if [(a["rank"], a["position"], a["batch_shape"][0]) for a in (solo, mixed)] != [
            (rank, 12298, 1), (rank, 12298, 1418)]:
        raise ValueError("bad rank, position or geometry")
    for k in ("batch_stride", "weight_dtype", "weight_shape", "weight_stride",
              "weight_sha256", "normalized_sha256", "linear_method", "checkpoint"):
        if solo[k] != mixed[k]:
            raise ValueError(f"site fingerprint changed across geometry: {k}")
    if solo["matched"]["sha256"] != mixed["solo"]["sha256"] or solo["differing_elements"] != 0:
        raise ValueError("mixed row failed exact solo counterfactual")
    if mixed["differing_elements"] < 1 or mixed["matched"]["sha256"] == solo["matched"]["sha256"]:
        raise ValueError("batch-dependent delta not reproduced")
    return [solo, mixed]


def main(run, timestamp, oracle, layer4):
    fidelity = assess_hc4(run, timestamp, oracle)
    if fidelity != json.loads(layer4.read_text()):
        raise ValueError("HC family replay perturbed prior diagnostic")
    captures = run / "target/captures"
    report = {"prior_assessment_exact": True, "sites": {}, "dispatch": {
        rank: value["dispatch"] for rank, value in fidelity["ranks"].items()}}
    for site, pattern in (
        ("layer3-mlp", "{label}-replay-rank{rank}.json"),
        ("layer4-attention", "hc4-replay-{label}-rank{rank}.json"),
    ):
        report["sites"][site] = {}
        for rank in range(2):
            a, b = [json.loads((captures / pattern.format(label=label, rank=rank)).read_text())
                    for label in ARMS]
            report["sites"][site][str(rank)] = verify_site(a, b, rank)
    return report


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

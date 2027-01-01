"""Collect matching pairs from the protected allocation campaign lab."""

import json
import sys
from pathlib import Path

from behavior_report import apps
from summarize import WAVES, measure, memory, sha


def load(path):
    return json.loads(path.read_bytes())


def collect(models, tier, prefix):
    result = {"files": {}, "panels": {}, "native": {}}
    for folder in sorted(Path("evaluation").glob("transfer-*")):
        for panel in sorted((folder / tier).glob("*")):
            label = f"{folder.name}/{panel.name}"
            ref = load(panel / f"{panel.name}-control.json")
            records = result["panels"][label] = {}
            for path in sorted(panel.glob("*.json")):
                row = records[path.stem] = load(path)
                if path.name == "paired.json":
                    continue
                assert row["base"] == ref["identity"]
                assert row["token_sha"] == ref["token_sha"]
                if row["name"] == "control":
                    continue
                policy = row["name"] if row["name"] != "trial" else folder.name[9:]
                meta = load(models / f"{tier}-{policy}.json")
                assert meta["sha256"] == row["identity"]
                result["files"][policy] = {
                    "bytes": meta["bytes"],
                    "sha256": meta["sha256"],
                    "donors": {k: meta["weights"][k][0] for k in meta["changed"]},
                }
    assert len({x["bytes"] for x in result["files"].values()}) == 1
    bundle = load(models / f"{tier}-microq-DF2-Vision.json")
    assert bundle["recovered_sha256"] == result["files"]["microq"]["sha256"]
    result["bundle"] = {
        k: bundle[k] for k in ("sha256", "bytes", "recovered_sha256", "carrier_sha256")
    }
    result["distribution"] = load(Path(f"logs/gen2dist-{tier}"))
    for variant in ("base", "trial"):
        root = Path(f"reports/{prefix}-{variant}-2-15-timing-1")
        result["native"][variant] = {
            "apps": apps(Path(f"reports/{prefix}-{variant}-2-15-apps-1")),
            "profile": sha((root / "profile.yaml").read_bytes()),
            "memory": memory(root, 2),
            "waves": {k: measure(root / f"{k}.json", n) for k, n in WAVES.items()},
        }
    base, trial = result["native"].values()
    assert base["profile"] == trial["profile"]
    for key in WAVES:
        assert base["waves"][key]["input"] == trial["waves"][key]["input"]
    for key, task in base["apps"]["tasks"].items():
        assert task["panel"] == trial["apps"]["tasks"][key]["panel"]
    return result


if __name__ == "__main__":
    for tier, prefix in [("IQ4R", "g2four"), ("IQ2R", "g2two")]:
        report = collect(Path(sys.argv[1]), tier, prefix)
        Path(f"{tier}-summary.json").write_text(json.dumps(report, indent=2) + "\n")

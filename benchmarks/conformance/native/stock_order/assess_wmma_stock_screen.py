"""Validate the physical IE-019 screen against the prior projection witness."""
from pathlib import Path
import json
import statistics
import sys

from assess_layer5 import assess

LABELS = ("solo-candidate0-trace", "mixed-candidate0-trace")


def screen(run, frozen, focal, prior):
    observations = assess(run, frozen, focal)
    capture = run / "target" / "captures"
    cases = {}
    for rank, stages in prior["projection"].items():
        arms = []
        for index, label in enumerate(LABELS):
            row = json.loads((capture / f"ie019-{label}-rank{rank}.json").read_text())
            if row["activation"] != stages["projection-input"]["operands"][index]["sha256"]:
                raise ValueError("wrong physical activation")
            if row["stock"] != stages["projection-local"]["operands"][index]["sha256"]:
                raise ValueError("observer changed stock local output")
            if row["expected"] != stages["projection-local"]["operands"][0]["sha256"]:
                raise ValueError("serial stock comparator changed frozen solo arithmetic")
            row["median_ms"] = {name: statistics.median(values)
                                for name, values in row["time_ms"].items()}
            arms.append(row)
        if arms[0]["weight"] != arms[1]["weight"]:
            raise ValueError("weight changed across geometries")
        cases[rank] = arms
    passed = all(
        arm["exact"] and arm["wrong_order_rejected"] and arm["peer_exact"] and arm["permutation"] and all(arm["shapes"].values())
        for arms in cases.values() for arm in arms
    )
    return dict(isolated_pass=passed, cases=cases, stock_fidelity=observations["stock_fidelity"],
                repeats=observations["candidate_repeatability"],
                full_logits=observations["timestamp_candidate_solo_vs_mixed"])


if __name__ == "__main__":
    run, frozen, focal, prior = map(Path, sys.argv[1:])
    print(json.dumps(screen(run, frozen, json.loads(focal.read_text()),
                            json.loads(prior.read_text())), indent=2))

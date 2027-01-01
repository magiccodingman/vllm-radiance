"""Fail closed to a pinned incumbent. No artifact mutation or publication."""

import math
import re
from statistics import median


def decide(incumbent, evidence):
    if not re.fullmatch("[0-9a-f]{64}", incumbent):
        raise ValueError("missing qualified baseline")
    failures = []
    try:
        candidate = evidence["candidate"]
        if not re.fullmatch("[0-9a-f]{64}", candidate) or candidate == incumbent:
            raise ValueError("candidate")
        if evidence["control"] != incumbent:
            raise ValueError("incumbent drift")
        for gate in ("compatible", "same_budget", "independent", "paired"):
            if evidence[gate] is not True:
                failures.append(gate)
        for panel in ("screen", "confirm", "fresh", "heldout"):
            row = evidence[panel]
            for key in ("mean", "p99", "flips", "ppl"):
                old, new = row[key]
                if not all(
                    type(v) in (int, float) and math.isfinite(v) and v >= 0
                    for v in (old, new)
                ):
                    raise ValueError(key)
                if key == "mean" and new >= old:
                    failures.append(panel + "/mean")
                if (
                    panel in ("fresh", "heldout")
                    and key != "mean"
                    and new > old * {"p99": 1.02, "flips": 1, "ppl": 1.002}[key]
                ):
                    failures.append(panel + "/" + key)
            if panel in ("fresh", "heldout"):
                lower = row["lower_gain"]
                if (
                    type(lower) not in (int, float)
                    or not math.isfinite(lower)
                    or lower <= 0
                ):
                    failures.append(panel + "/uncertain")
        for mode in ("target", "adaptive"):
            if mode not in evidence:
                failures.append(mode + "/unmeasured")
                continue
            if (
                type(evidence[mode]["tasks"]) is not int
                or evidence[mode]["lost_tasks"] != []
                or evidence[mode]["tasks"] < 35
            ):
                failures.append(mode + "/tasks")
            for workload in ("shared1", "unique4", "shared16", "unique32", "long1"):
                ratios = evidence[mode]["speed_ratios"][workload]
                if len(ratios) < 3:
                    failures.append(mode + "/insufficient_repeats")
                    break
                if not all(
                    type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in ratios
                ):
                    raise ValueError(workload)

                if median(ratios) < 0.97:
                    failures.append(mode + "/" + workload)
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        failures.append("invalid or missing evidence " + str(error))
    return {"selected": incumbent if failures else candidate, "failures": failures}


def shortlist(tier, incumbent, root):
    """Freeze one candidate before opening final evaluation data."""
    import json

    path = root / "transfer-group-gradient-robust" / tier
    ranks = {}
    for name in ("gradient", "robust"):
        gains = []
        identities = set()
        tokens = set()
        for panel in ("screen", "confirm"):

            def read(key, panel=panel):
                return json.loads((path / panel / f"{panel}-{key}.json").read_text())

            a, b = read("control"), read(name)
            if not (
                a["base"] == b["base"] == a["identity"] == incumbent
                and a["token_sha"] == b["token_sha"]
                and a["panel"] == b["panel"] == panel
                and a["name"] == "control"
                and b["name"] == name
                and a["metrics"]["n"] == b["metrics"]["n"] == 8192
            ):
                raise ValueError("unpaired development data")
            identities.add(b["identity"])
            tokens.add(a["token_sha"])
            values = [r["metrics"]["mean"] for r in (a, b)]
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError("invalid score")
            gains.append(1 - values[1] / values[0])
        if len(identities) != 1 or len(tokens) != 2:
            raise ValueError("identity or panel drift")
        ranks[name] = min(gains)
    winner = max(ranks, key=ranks.get)
    return winner if ranks[winner] > 0 else "original"


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from pricing.tiers import PINS

    print(shortlist(sys.argv[1], PINS[sys.argv[1]], Path("evaluation")))

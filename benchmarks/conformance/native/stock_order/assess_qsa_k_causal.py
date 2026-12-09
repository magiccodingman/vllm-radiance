"""Compare seeded K substitution, stock no-op arms and frozen verifier outputs."""

import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess as assess_window
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(run, control, *, verifier_position):
    result = assess_window(run, verifier_position, include_fingerprints=True)
    frozen = assess_window(control, verifier_position, include_fingerprints=True)
    arms = read_rows(run / "held-width3.json")
    captures = run / "captures"
    original = control / "captures"
    groups = {r: read_rows(captures / f"qsa-compressed-groups-rank{r}.jsonl") for r in (0, 1)}
    previous = {r: read_rows(original / f"qsa-compressed-groups-rank{r}.jsonl") for r in (0, 1)}
    interventions = {r: read_rows(captures / f"qsa-k-causal-rank{r}.jsonl") for r in (0, 1)}
    output = []
    for i, (arm, actual, prior) in enumerate(zip(arms, result["arms"], frozen["arms"], strict=True)):
        if actual["label"] != prior["label"] or actual["rows"] != prior["rows"]:
            raise ValueError("causal experiment changed verifier admission")
        active = arm["label"] == "later-peer"
        if not active and actual != prior:
            raise ValueError("no-op arm changed the frozen verifier receipt")
        owner = "ie004-" + next(x["owner"] for x in arm["outputs"] if x["case"] == "timestamp")
        diffs = []
        for r in (0, 1):
            intervention, = [x for x in interventions[r] if exact_native_id(x["owner"], owner)]
            group, = [x for x in groups[r] if exact_native_id(x["owner"], owner)]
            if intervention["position"] != 10903 or intervention["changed"] is not active:
                raise ValueError("unexpected intervention scope")
            changed = [j for j, (a, b) in enumerate(zip(
                group["group_sha256"], previous[r][i]["group_sha256"], strict=True)) if a != b]
            if changed != ([2725] if active else []):
                raise ValueError("causal experiment altered an unexpected compressed group")
            restored = group["group_sha256"][2725] == previous[r][0]["group_sha256"][2725]
            diffs.append(dict(rank=r, changed_groups=changed, group_matches_baseline=restored))
        output.append(dict(arm=arm["label"], substitution_changed=active, groups=diffs,
                           verifier_exact_to_original=actual["timestamp_fingerprints"] == prior["timestamp_fingerprints"],
                           verifier_exact_to_baseline=actual["timestamp_equal_to_baseline"]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

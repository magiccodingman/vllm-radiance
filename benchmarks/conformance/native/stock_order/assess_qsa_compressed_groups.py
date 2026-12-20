"""Locate changed visible QSA groups relative to the authenticated cache boundary."""

import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess as assess_window
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(run, control, *, verifier_position, group_position=10974):
    current = assess_window(run, verifier_position, include_fingerprints=True)
    reference = assess_window(control, verifier_position, include_fingerprints=True)
    if current != reference:
        raise ValueError("group observer changed the frozen verifier receipt")
    arms = read_rows(run / "held-width3.json")
    ratio = 4
    cached_tokens = current["device_cached_tokens"]
    if cached_tokens % ratio:
        raise ValueError("cache boundary splits a compression group")
    cached_groups = cached_tokens // ratio
    results = []
    for rank in (0, 1):
        path = run / "captures" / f"qsa-compressed-groups-rank{rank}.jsonl"
        receipts = read_rows(path)
        baseline = None
        for arm in arms:
            focal, = [item for item in arm["outputs"] if item["case"] == "timestamp"]
            owner = "ie004-" + focal["owner"]
            item, = [record for record in receipts if exact_native_id(record["owner"], owner)]
            group = item["group_sha256"]
            if (item["position"] != group_position or len(group) != item["visible"]
                    or len(group) != (item["position"] + 1) // ratio):
                raise ValueError("group receipt does not match the focal visible span")
            for fingerprint in group:
                require_sha(fingerprint)
            if baseline is None:
                baseline = group
            changed = [i for i, (a, b) in enumerate(zip(baseline, group, strict=True)) if a != b]
            results.append(dict(rank=rank, arm=arm["label"], visible=len(group),
                                cached_groups=cached_groups, changed=changed,
                                cached_changed=sum(i < cached_groups for i in changed),
                                new_changed=sum(i >= cached_groups for i in changed)))
    return dict(observer_exact=True, position=group_position, compression_ratio=ratio, arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--group-position", type=int, default=10974)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

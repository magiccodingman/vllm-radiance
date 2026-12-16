"""Locate the first unequal final mixer or vocabulary boundary on the held-out panel."""

import argparse
import json
from pathlib import Path

from assess_heldout_qsa7_candidate import assess as assess_candidate
from assess_successor_stock_holdout import read

SITES = (
    "final.residual_in", "final.block_in", "final.injection_in",
    "final.multistream", "final.sample", "lm-head.hidden", "lm-head.local",
)


def assess(root, stock, predecessor):
    report = assess_candidate(root, stock)
    prior = assess_candidate(predecessor, stock)
    observer = root / "panel-1/observer"
    for rank, arm in report["ranks"].items():
        previous = prior["ranks"][rank]
        def identities(receipts):
            return [{key: value for key, value in case.items() if key != "prepared_gpu_ms"}
                    for case in receipts]

        if (arm["comparisons"] != previous["comparisons"]
                or identities(arm["receipts"]) != identities(previous["receipts"])):
            raise ValueError("the passive head observer changed the predecessor panel")
        digests = []
        for case in arm["receipts"]:
            step, slot = case["step"], case["slot"]
            boundaries = {}
            for site in SITES:
                path = observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json"
                item = read(path)
                values = item["sha256"]
                if item != dict(rank=rank, step=step, slot=slot, site=site, sha256=values) or len(values) != 4:
                    raise ValueError(f"bad final boundary receipt at {path.name}")
                boundaries[site] = values
            digests.append(boundaries)
        arm["final_boundaries"] = digests
        for reference, comparison in zip(digests[1:], arm["comparisons"], strict=True):
            comparison["changed_positions_at_final_boundaries"] = {
                site: [45 + row for row, (left, right) in enumerate(
                    zip(digests[0][site], reference[site], strict=True)
                ) if left != right]
                for site in SITES
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "predecessor"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock, args.predecessor), indent=2))

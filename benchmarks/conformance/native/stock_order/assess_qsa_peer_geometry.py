"""Authenticate the stock QSA peer-geometry witness on both ranks."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS
from qwen_r9700_lab.invariance_screen import assess_target_fidelity

EXPECTED = {"baseline": (2718, 1294), "swap": (2718, 1294), "later-peer": (2725, 1301)}


def focal_rows(root):
    waves = rows(root, "held-width3.json")
    if tuple(wave["label"] for wave in waves) != PLACEMENTS:
        raise ValueError("expected all three frozen placement labels")
    return {wave["label"]: next(item for item in wave["outputs"] if item["case"] == "timestamp")
            for wave in waves}


def assess(root, original):
    focal = focal_rows(root)
    prior = focal_rows(original)
    for label, item in focal.items():
        if item["cached"] != 10880 or item["prompt_sha256"] != prior[label]["prompt_sha256"]:
            raise ValueError("peer geometry experiment changed focal history or cache anchor")
    geometry = {}
    for rank in range(2):
        events = rows(root, f"captures/qsa-prefill-owner-rank{rank}.jsonl")
        if len(events) != len(focal):
            raise ValueError("one measured owner mask per wave and rank is required")
        for (label, item), event in zip(focal.items(), events, strict=True):
            packed, physical = EXPECTED[label]
            if (event["owner"], event["mode"], event["packed"], event["physical"],
                    event["owned"], event["slots"]) != (item["owner"], "PIECEWISE", packed, physical, 1424, 2):
                raise ValueError(f"rank {rank} {label} did not exercise the declared geometry: {event}")
            geometry[label] = {key: value for key, value in event.items() if key != "owner"}
    observed, descriptors = verifier_observations(root, root, selector_required=False)
    grouped = {
        label: [replace(item, case=item.case.split(":", 1)[1]) for item in observed
                if item.case.startswith(label + ":timestamp:")]
        for label in PLACEMENTS
    }
    reference = grouped["baseline"]
    required = [(item.case, item.surface) for item in reference]
    if len(required) != 24 or len(set(required)) != 24:
        raise ValueError("missing focal committed verifier rows")
    fidelity = {}
    for label in PLACEMENTS[1:]:
        if any(descriptors.get((label + ":" + case, surface)) != descriptors[("baseline:" + case, surface)]
               for case, surface in required):
            raise ValueError("focal verifier dtype differed")
        fidelity[label] = assess_target_fidelity(required, reference, grouped[label])
    return dict(owner_geometry_both_ranks=geometry, focal_stock_wire={
        label: {key: value for key, value in item.items() if key != "owner"} for label, item in focal.items()
    }, focal_verifier_fidelity=fidelity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

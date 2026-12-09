"""Compare every logical focal input row used by the layer-8 GDN recurrence."""

import argparse
import json
from pathlib import Path

from assess_gdn8_peer import assess as assess_components
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS


def assess(run, prior):
    components = assess_components(run, prior)
    wave = rows(run, "held-width3.json")
    focal_owners = [next(item["owner"] for item in w["outputs"] if item["case"] == "timestamp") for w in wave]
    results = {}
    for rank in (0, 1):
        stream = rows(run, f"captures/qsa-gdn8-span-rank{rank}.jsonl")
        if len(stream) != len(PLACEMENTS):
            raise ValueError("GDN focal full-span placement panel is incomplete")
        by_owner = {trace["owner"]: trace for trace in stream}
        captured = [by_owner[owner] for owner in focal_owners]
        original = captured[0]["spans"]
        pairs = results[str(rank)] = {}
        for placement, trace in zip(PLACEMENTS[1:], captured[1:], strict=True):
            compared = trace["spans"]
            logical = trace["logical"].index("timestamp")
            first_position = trace["positions"][logical] - 1423
            if first_position != 10880 or original.keys() != compared.keys():
                raise ValueError("GDN spans differ in logical position or surface coverage")
            changes = {}
            for site, item in original.items():
                peer = compared[site]
                if len(item["rows"]) != 1424 or any(item[k] != peer[k] for k in ("shape", "dtype")):
                    raise ValueError("GDN comparison changed operand dimensions")
                positions = [first_position+i for i, (left, right) in enumerate(
                    zip(item["rows"], peer["rows"], strict=True)) if left != right]
                changes[site] = dict(shape=item["shape"], dtype=item["dtype"],
                                     differing_rows=len(positions), differing_positions=positions)
            pairs[placement] = dict(spans=changes, components=components[str(rank)][placement])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

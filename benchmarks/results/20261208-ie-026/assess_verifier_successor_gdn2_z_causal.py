"""Assess the Z-only intervention without conflating unrelated QKV or exit differences."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_layer2 import state
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, candidate, reference):
    results = {}
    for rank in (0, 1):
        left, stock, trial = capture(solo, rank, 5), capture(mixed, rank, 8), capture(candidate, rank, 8)
        if left[2] != stock[2] or stock[2] != trial[2]:
            raise ValueError("Z intervention changed the frozen focal input or proposal")
        cert, = [x for x in reference["cells"] if x["rank"] == rank]
        applied = read(candidate / "panel-3/observer", f"successor-gdn2-z-intervention-rank-{rank}.json")
        if applied != {
            "rank": rank, "step": 8, "position": 55,
            "reference_sha256": cert["z_position55_sha256"], "other_words_exact": True,
        }:
            raise ValueError("missing authenticated Z intervention receipt")
        if (state(mixed, rank, 8)["convolution_sha256"] != state(candidate, rank, 8)["convolution_sha256"]
                or state(mixed, rank, 8)["recurrent_sha256"] != state(candidate, rank, 8)["recurrent_sha256"]):
            raise ValueError("intervention changed the layer-two incoming state")
        baseline, corrected = compare(left[0], stock[0]), compare(left[0], trial[0])
        if (baseline["gdn.z"] != [55] or corrected["gdn.z"]
                or baseline["gdn.qkv"] != corrected["gdn.qkv"]
                or corrected["exit.00.block"] or corrected["exit.01.block"]):
            raise ValueError("Z intervention failed its independent restoration guards")
        results[rank] = {
            "stock_mixed_differences_from_solo": baseline,
            "corrected_mixed_differences_from_solo": corrected,
            "raw_target_logits_match_solo": left[1]["hashes"]["target_logits"] == trial[1]["hashes"]["target_logits"],
            "accepted_ids_match_solo": left[1]["emitted_token_sha256"] == trial[1]["emitted_token_sha256"],
            "intervention": applied,
        }
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            rel = f"panel-3/{wave}{suffix}"
            if (mixed / rel).read_bytes() != (candidate / rel).read_bytes():
                raise ValueError("observer-off control changed")
    restored = read(candidate, "restored-stream.json")
    if not restored["done"] or not restored["content_chunks"] or not restored["finish_events"]:
        raise ValueError("missing restored stream smoke")
    return {"ranks": results, "restored_stream": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "candidate", "reference"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.candidate,
                            json.loads(args.reference.read_text())), indent=2))

"""Locate the first observed block-three MoE difference at the authenticated successor."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed):
    ranks = {}
    for rank in (0, 1):
        snapshots = []
        for trial, control, step in ((solo, frozen_solo, 5), (mixed, frozen_mixed, 8)):
            current, verifier, ids = capture(trial, rank, step)
            prior, stock, stock_ids = capture(control, rank, step)
            if (ids != stock_ids or any(current.get(key) != value for key, value in prior.items())
                    or any(verifier["hashes"][key] != stock["hashes"][key]
                           for key in ("hidden", "target_logits"))
                    or verifier["emitted_token_sha256"] != stock["emitted_token_sha256"]):
                raise ValueError("MoE taps disturbed the frozen witness")
            snapshots.append(current)
        d = compare(*snapshots)
        prefix = "successor.layer3.moe."
        stages = {key.removeprefix(prefix): value for key, value in d.items()
                  if key.startswith(prefix)}
        common = {"input", "router_logits", "routed", "shared"}
        if not common.issubset(stages) or d["layer3.mlp_input"] or d["layer3.mlp_result"] != [53]:
            raise ValueError(f"missing MoE boundaries or changed frontier: {sorted(common - stages.keys())}")
        has_topk = {"topk_ids", "topk_weights"}.issubset(stages)
        if ("topk_ids" in stages) != ("topk_weights" in stages):
            raise ValueError("incomplete modular top-k observation")
        ranks[rank] = {
            "differing_device_positions": stages,
            "observed_modular_topk": has_topk,
            "block_three_exit_differing_positions": d["exit.03.block"],
        }
    for trial, control in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (trial / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("observer-off wire changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("missing restored endpoint stream")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "frozen_solo", "frozen_mixed"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed), indent=2))

"""Find the next post-attention boundary after canonical successor QKV."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed):
    ranks = {}
    order = ("pre_combine", "norm", "down", "silu", "up")
    for rank in (0, 1):
        arms = []
        for trial, frozen, step in ((solo, frozen_solo, 5), (mixed, frozen_mixed, 8)):
            current, verifier, ids = capture(trial, rank, step)
            prior, stock, stock_ids = capture(frozen, rank, step)
            # The only replaced observations are the packed operands, saved
            # privately and excluded from the boundary hash map at drain.
            if (ids != stock_ids or any(current.get(k) != v for k, v in prior.items())
                    or any(verifier["hashes"][key] != stock["hashes"][key]
                           for key in ("hidden", "target_logits"))
                    or verifier["emitted_token_sha256"] != stock["emitted_token_sha256"]):
                raise ValueError("post-attention trace changed the frozen causal replay")
            arms.append(current)
        d = compare(*arms)
        if d["layer3.attention_result"] or d["exit.03.block"] != [53]:
            raise ValueError("block-three frontier changed")
        stages = {key: d[f"successor.layer3.mlp.{key}"] for key in order}
        ranks[rank] = {
            "mlp_hc_differing_positions": stages,
            "first_mlp_hc_difference": next((key for key in order if stages[key]), None),
            "mlp_input_differing_positions": d["layer3.mlp_input"],
            "mlp_result_differing_positions": d["layer3.mlp_result"],
            "block_three_exit_differing_positions": d["exit.03.block"],
        }
    for trial, frozen in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (trial / rel).read_bytes() != (frozen / rel).read_bytes():
                    raise ValueError("observer-off control changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"]
               for item in restored.values()):
        raise ValueError("missing experimental stream restoration")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "frozen_solo", "frozen_mixed"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed), indent=2))

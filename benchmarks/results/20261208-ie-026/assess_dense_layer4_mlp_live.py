"""Verify layer-four HC-up readback and compare independently captured MoE stages."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_hc_readback import assess as check_readback
from assess_layer3_qsa_family import groups
from verify_layer0_moe_operands import groups as moe_groups


def assess(run, frozen):
    result = check_readback(run, frozen, site="layer4-mlp")
    if (run / "grouped/0.json").read_bytes() != (frozen / "grouped/0.json").read_bytes():
        raise ValueError("Short-peer control wire changed")
    for row in result["focal_wire"]:
        peer = row["peer_vs_frozen"]
        if peer["changed_selected"] or not all(peer[f"exact_{k}"] for k in ("tokens", "text", "finish", "top")):
            raise ValueError(f"Mixed peer response changed in wave {row['sample']}")
    for record in result["ranks"]:
        rank = record["rank"]
        decoder = f"mixed-boundary-rank-{rank}.jsonl"
        old, new = [groups(read_lines(root, decoder), 280) for root in (frozen, run)]
        for wave, (before, after) in enumerate(zip(old, new, strict=True)):
            cutoff = 280 if wave == 3 else next(
                i for i, e in enumerate(after) if (e["layer"], e["stage"]) == (4, "mlp-input")
            )
            if before[:cutoff] != after[:cutoff]:
                raise ValueError(f"Frozen decoder prefix changed on rank {rank} wave {wave}")
        held = read_lines(run, f"hc-up-layer4-mlp-unplanned-rank-{rank}.jsonl")
        if held != [{"rank": rank, "rows": 2168, "start": 4, "status": "stock-unplanned"}]:
            raise ValueError(f"Missing short-peer bypass on rank {rank}")
        panels = moe_groups(run, rank, layer=4)
        branches = []
        for wave in (4, 5):
            base, mixed = panels[0], panels[wave]
            changed = {key: len(compare_history(base[key], mixed[key], span=2164)) for key in base}
            if changed["router-input"]:
                raise ValueError(f"MoE input still differs on rank {rank} wave {wave}")
            branches.append({"wave": wave, "changed_blocks": changed})
        record["moe_branches"] = branches
    return {"run": run.name, "frozen": frozen.name, "held_out_wire_exact": True, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

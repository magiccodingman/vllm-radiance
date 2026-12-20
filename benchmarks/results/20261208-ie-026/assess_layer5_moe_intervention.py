"""Assess one layer-five projection arm against the authenticated stock panel."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_grouped_wire import comparisons
from assess_layer3_4_handoff import verify_moe_readback
from assess_layer3_qsa_family import groups
from dense_layer2_moe_capture import ROWS
from verify_layer0_moe_operands import groups as stock_groups


def assess(run, frozen, site, *, layer=5):
    if (run / "grouped/0.json").read_bytes() != (frozen / "grouped/0.json").read_bytes():
        raise ValueError("unmodified short-peer wire changed")
    ranks = []
    for rank in (0, 1):
        receipts = verify_moe_readback(run, rank, ROWS, dense=True, layer=layer, selected_site=site)
        trace = f"mixed-boundary-rank-{rank}.jsonl"
        prior, live = (groups(read_lines(root, trace), 280) for root in (frozen, run))
        records = read_lines(run, f"layer{layer}-moe-rank-{rank}.jsonl")
        stock = stock_groups(frozen, rank, layer=layer)
        panels = groups(records, len(records) // len(ROWS))
        fixed = {"router", "shared-gate", "shared-gate_up_proj", "shared-down_proj"}
        if site == "router":
            fixed.add("shared-output")
        details = []
        for wave, (old, new, old_moe, new_moe, rows) in enumerate(
            zip(prior, live, stock, panels, ROWS, strict=True)
        ):
            for before, after in zip(old, new, strict=True):
                if after["rank"] != rank or after["rows"] != rows:
                    raise ValueError("decoder geometry or rank changed")
                if wave != 3 and (after["layer"], after["stage"]) == (layer, "mlp-output"):
                    break
                if before != after:
                    raise ValueError("frozen decoder input changed")
            outputs = {item["stage"]: item for item in new_moe}
            for stage, observed in outputs.items():
                if observed["rank"] != rank or observed["rows"] != rows:
                    raise ValueError("MoE geometry or rank changed")
                if (stage in fixed or wave == 3) and observed != old_moe[stage]:
                    raise ValueError(f"untreated MoE stage changed at rank {rank} wave {wave}: {stage}")
            if not fixed <= outputs.keys() or len(outputs) != len(new_moe):
                raise ValueError("incomplete MoE panel")
            if wave in (4, 5):
                details.append({"wave": wave,
                                "final_changed_ranges_vs_live_solo": compare_history(
                                    panels[0][-1], outputs["final-output"], span=2164),
                                "changed_blocks_vs_stock": {
                                    stage: len(compare_history(old_moe[stage], observed, span=2164))
                                    for stage, observed in outputs.items()
                                },
                                "changed_blocks_vs_live_solo": {
                                    before["stage"]: len(compare_history(before, after, span=2164))
                                    for before, after in zip(panels[0], new_moe, strict=True)
                                }})
        ranks.append({"rank": rank, "readbacks": len(receipts), "waves": details})
    solo = json.loads((run / "solo/0.json").read_bytes())["focal"]
    wire = []
    for repeat in (1, 2):
        relative = Path("grouped") / f"{repeat}.json"
        before, after = (json.loads((root / relative).read_bytes()) for root in (frozen, run))
        peer = comparisons([(before["peer"], after["peer"])])[0]
        wire.append({"repeat": repeat, "peer_vs_stock": peer,
                     "focal_vs_solo": comparisons([(solo, after["focal"])])[0]})
    return {"run": run.name, "frozen": frozen.name, "site": site, "ranks": ranks, "wire": wire}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("site", choices=("router", "shared-down_proj"))
    parser.add_argument("--layer", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.site, layer=args.layer), indent=2))

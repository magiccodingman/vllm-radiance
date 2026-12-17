"""Locate the block-two boundary after sealed block-one MLP closure."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_successor_stock_holdout import read

STAGES = (
    "layer2.input", "layer2.prior_block", "layer2.prior_injection", "layer2.after_ple",
    "layer2.pre_mix_block", "layer2.pre_mix_injection",
    "attn_hc2.residual_in", "attn_hc2.block_in", "attn_hc2.injection_in",
    "attn_hc2.residual_out", "attn_hc2.norm", "attn_hc2.down_packed", "attn_hc2.silu", "attn_hc2.up",
    "layer2.attention_residual", "layer2.attention_injection", "layer2.attention_input",
    "gdn.qkv", "gdn.a", "gdn.b", "gdn.conv", "gdn.recurrent", "gdn.z", "gdn.normalized",
    "gdn.out_local", "gdn.out_reduced", "layer2.attention_result",
    "mlp_hc2.residual_in", "mlp_hc2.block_in", "mlp_hc2.injection_in", "mlp_hc2.residual_out",
    "mlp_hc2.norm", "mlp_hc2.down_packed", "mlp_hc2.silu", "mlp_hc2.up",
    "layer2.mlp_injection", "layer2.mlp_residual", "layer2.mlp_input", "layer2.mlp_result", "exit.02.block",
)
REQUIRED = {
    "layer2.input", "layer2.prior_block", "layer2.prior_injection", "layer2.attention_input",
    "layer2.attention_result", "layer2.mlp_input", "layer2.mlp_result", "exit.02.block",
}


def assess(root, stock, gdn, hc, ple, frontier, attention, mlp, attention_candidate, predecessor, *, allow_downstream_change=False):
    from assess_heldout_dictionary_mlp1_candidate import assess as assess_mlp
    from assess_heldout_dictionary_ple_candidate import assessed_placements

    current = assess_mlp(root, stock, gdn, hc, ple, frontier, attention, mlp, attention_candidate)
    frozen = read(predecessor)
    for field in ("ranks", "block_one", "attn_hc1", "mlp1", "sealed_placements"):
        actual = json.loads(json.dumps(current[field]))
        expected = frozen[field]
        if field == "ranks" and allow_downstream_change:
            downstream = {"first_unequal_exit", "unequal_exits", "raw_target_logits_exact"}
            for rank, arms in actual.items():
                for arm, old in zip(arms, expected[rank], strict=True):
                    if any(arm[key] != old[key] for key in old.keys() - downstream):
                        raise ValueError("block-two intervention changed a frozen verifier control")
            continue
        if actual != expected:
            raise ValueError(f"block-two observation changed the previous {field} evidence")
    placements, _ = assessed_placements(root / "panel-1/observer")
    block_two = trace_block_two(root, placements, first_position=46)
    return dict(block_two=block_two, sealed_placements=current["sealed_placements"], verifier=current["ranks"],
                observer_off_positions_exact=current["observer_off_positions_exact"],
                restored_stream=current["restored_stream"])


def trace_block_two(root, placements, *, first_position):
    observer = root / "panel-1/observer"
    block_two = {}
    for rank in (0, 1):
        frames = []
        for step, slot, rows in placements:
            sites = {site: fingerprint(observer, rank, step, slot, site) for site in STAGES
                     if (observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file()}
            if not REQUIRED <= sites.keys():
                raise ValueError(f"incomplete block-two evidence: {sorted(REQUIRED - sites.keys())}")
            frames.append(dict(step=step, slot=slot, rows=rows, sites=sites))
        solo = frames[0]["sites"]
        for frame in frames:
            if frame["sites"].keys() != solo.keys():
                raise ValueError("block-two site coverage changed across placements")
            frame["differences"] = [{
                "site": site, "positions": [
                    first_position + i for i, (a, b) in enumerate(zip(solo[site], frame["sites"][site], strict=True)) if a != b
                ],
            } for site in STAGES if site in solo and solo[site] != frame["sites"][site]]
        block_two[rank] = frames
    return block_two


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier", "attention", "mlp",
                 "attention_candidate", "predecessor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-downstream-change", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.ple, args.frontier,
                            args.attention, args.mlp, args.attention_candidate, args.predecessor,
                            allow_downstream_change=args.allow_downstream_change), indent=2))

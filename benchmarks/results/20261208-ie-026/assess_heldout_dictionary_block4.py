"""Connect the token-45 producer to early exits and grade the block-four frontier."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_block3_cache import assess as assess_cache
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read


PRODUCER_STAGES = (
    "gdn0.qkvz_raw", "gdn0.ba_raw", "gdn0.qkv", "gdn0.conv", "gdn0.recurrent", "gdn0.normalized",
    *(f"producer.exit.00.{kind}" for kind in ("residual", "block", "injection")),
    "layer1.carried_block", "layer1.attention_input", "layer1.attention_result",
    *(f"producer.exit.01.{kind}" for kind in ("residual", "block", "injection")),
    "layer2.input", "layer2.prior_block", "layer2.attention_input", "layer2.attention_result",
    *(f"producer.exit.02.{kind}" for kind in ("residual", "block", "injection")),
    "layer3.input", "successor.layer3.carried_block", "successor.layer3.carried_injection",
    "attn_hc3.residual_in", "attn_hc3.block_in", "attn_hc3.residual_out", "attn_hc3.norm",
    "attn_hc3.down_packed", "attn_hc3.silu", "attn_hc3.up", "layer3.attention_input", "qsa.input", "qsa.raw-qkv",
)
HC = ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down_packed", "silu", "up")
STAGES = (
    "layer4.input", "successor.layer4.carried_block", "successor.layer4.carried_injection",
    *(f"attn_hc4.{site}" for site in HC),
    "layer4.attention_input", "gdn4.qkvz_input", "gdn4.qkvz_raw", "gdn4.qkvz_replayed",
    "gdn4.ba_raw", "gdn4.qkv", "gdn4.a", "gdn4.b", "gdn4.conv", "gdn4.recurrent", "gdn4.z",
    "gdn4.normalized", "gdn4.out_local", "gdn4.out_replayed", "gdn4.out_reduced",
    "layer4.attention_result", *(f"mlp_hc4.{site}" for site in HC),
    "layer4.mlp_input", "layer4.mlp_result", "exit.04.block",
)
REQUIRED = {"layer4.input", "layer4.attention_input", "gdn4.qkvz_raw", "gdn4.conv",
            "gdn4.recurrent", "gdn4.out_local", "layer4.attention_result", "layer4.mlp_input", "exit.04.block"}


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified,
           candidate, output_trial, predecessor, *, partial_placement=False):
    current = assess_cache(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified,
                           candidate=candidate, output_trial=output_trial, partial_placement=partial_placement)
    frozen = read(predecessor)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    for rank in (0, 1):
        cases = current["output_intervention"][rank]
        old = frozen["output_intervention"][str(rank)]
        producer = cases[0]["writer_sites"]
        obs = []
        for (step, slot, rows), case, prior in zip(placements, cases, old, strict=True):
            earlier = case["writer_sites"]
            if (not case["block_three_exact"]
                    or any(earlier[key] != digest for key, digest in prior["writer_sites"].items())):
                raise ValueError("block-four trace changed exact block-three output or its frozen producer evidence")
            if not all(f"producer.exit.{layer:02d}.block" in earlier for layer in (0, 1, 2)):
                raise ValueError("token-45 producer trace missed an early block exit")
            sites = {site: fingerprint(observer, rank, step, slot, site) for site in STAGES
                     if (observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file()}
            if not REQUIRED <= sites.keys() or (obs and sites.keys() != obs[0]["sites"].keys()):
                raise ValueError("incomplete or geometry-dependent block-four observation")
            obs.append(dict(step=step, slot=slot, rows=rows, writer_step=case["writer_step"], writer_row=case["writer_row"],
                            writer_differences=[site for site in PRODUCER_STAGES
                                                if site in earlier and site in producer and earlier[site] != producer[site]],
                            writer_asymmetric_sites=sorted(earlier.keys() ^ producer.keys()),
                            writer_sites=earlier, sites=sites))
        solo = obs[0]["sites"]
        for case in obs:
            case["positions_different"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(solo[site], case["sites"][site], strict=True)) if a != b]
                for site in STAGES if site in solo and solo[site] != case["sites"][site]
            }
        result[rank] = obs
    return dict(ranks=result, verifier=current["verifier"], restored_stream=current["restored_stream"],
                all_four_predecessor_controls_exact=current["all_four_predecessor_controls_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "checkpoint", "frontier", "split", "repaired", "recurrent_capture",
                 "baseline", "verified", "candidate", "output_trial", "predecessor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--partial-placement", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))

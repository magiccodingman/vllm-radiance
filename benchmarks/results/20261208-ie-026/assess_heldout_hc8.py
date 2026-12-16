"""Locate and independently assess the held-out block-8 MLP transition."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_heldout_gdn8 import compare_projection
from assess_heldout_qsa7_candidate import assess as grade_qsa
from assess_successor_stock_holdout import read
from replay_qwen4_hc_projection import load_weight


def stage_receipts(observer, rank, step, slot):
    taps = {}
    for prefix in ("attn_hc8.", "mlp_hc8."):
        for path in observer.glob(f"heldout-{prefix}*-rank-{rank}-step-{step:03}.json"):
            item = read(path)
            if (item["rank"], item["step"], item["slot"], len(item["sha256"])) != (
                rank, step, slot, 4
            ) or not item["site"].startswith(prefix):
                raise ValueError("invalid block-8 HyperConnection boundary receipt")
            taps[item["site"]] = item["sha256"]
    if not {"mlp_hc8.residual_in", "mlp_hc8.block_in", "mlp_hc8.injection_in"} <= taps.keys():
        raise ValueError("missing block-8 MLP transition inputs")
    return taps


def assess(root, stock, prior, model):
    current, old = (grade_qsa(run, stock) for run in (root, prior))
    observer = root / "panel-1/observer"
    packed, _ = load_weight(model, layer=8, branch="mlp")
    index = read(model / "model.safetensors.index.json")["weight_map"]
    key = "model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        up = shard.get_tensor(key)
    if up.shape != (8192, 256) or up.dtype != torch.bfloat16:
        raise ValueError("unexpected block-8 HC-up checkpoint descriptor")
    ranks = {}
    for rank in (0, 1):
        if current["ranks"][rank]["comparisons"] != old["ranks"][rank]["comparisons"]:
            raise ValueError("HC taps changed the previous combined candidate behavior")
        layouts = [(item["step"], item["slot"], item["rows"]) for item in current["ranks"][rank]["receipts"]]
        solo = stage_receipts(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = stage_receipts(observer, rank, step, slot)
            if solo.keys() != other.keys():
                raise ValueError("held-out HyperConnection site coverage differs")
            diffs = {site: [45 + i for i, (a, b) in enumerate(zip(values, other[site], strict=True)) if a != b]
                     for site, values in solo.items() if values != other[site]}
            differences.append(dict(step=step, slot=slot, rows=rows, different_sites=diffs))
        projections = {}
        if {"mlp_hc8.norm", "mlp_hc8.down_packed", "mlp_hc8.silu", "mlp_hc8.up"} <= solo.keys():
            projections = {kind: compare_projection(observer, rank, layouts, kind, weight, family="hc8")
                           for kind, weight in (("down", packed), ("up", up))}
        ranks[rank] = dict(observed_sites=sorted(solo), differences=differences, projections=projections)
    return dict(ranks=ranks, restored_stream=current["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.prior, args.model), indent=2))

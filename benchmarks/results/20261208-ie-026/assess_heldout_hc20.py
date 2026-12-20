"""Find the first block-20 difference with the dense family tail held fixed."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_heldout_gdn8 import compare_projection
from assess_heldout_qsa7_candidate import assess as grade_qsa
from assess_successor_stock_holdout import read
from replay_qwen4_hc_projection import load_weight


def boundaries(observer, rank, step, slot):
    sites = {}
    for prefix in ("layer20.", "gdn20.", "mlp_hc20.", "exit.19.", "exit.20."):
        for path in observer.glob(f"heldout-{prefix}*-rank-{rank}-step-{step:03}.json"):
            item = read(path)
            site = path.name.removeprefix("heldout-").rsplit("-rank-", 1)[0]
            if (item["site"], item["rank"], item["step"], item["slot"], len(item["sha256"])) != (
                site, rank, step, slot, 4
            ):
                raise ValueError("invalid block-20 boundary evidence")
            sites[site] = item["sha256"]
    expected = {"layer20.input", "layer20.hc_attention_return", "layer20.hc_mlp_input",
                "mlp_hc20.residual_in", "mlp_hc20.block_in", "mlp_hc20.injection_in",
                "exit.19.block", "exit.19.residual", "exit.19.injection", "exit.20.block"}
    if not expected <= sites.keys():
        raise ValueError(f"missing block-20 boundaries {sorted(expected - sites.keys())}")
    return sites


def family_receipts(observer):
    results = {}
    for path in observer.glob("heldout-family-*.json"):
        item = read(path)
        item.pop("prepared_gpu_ms")
        results[path.name] = item
    if len(results) != 496:
        raise ValueError("expected strict coverage for all 62 family sites, ranks and placements")
    return results


def assess(root, stock, prior, model):
    current, baseline = [grade_qsa(path, stock) for path in (root, prior)]
    observer, previous = [p / "panel-1/observer" for p in (root, prior)]
    if family_receipts(observer) != family_receipts(previous):
        raise ValueError("block-20 taps changed the authenticated dense projection family")
    packed, _ = load_weight(model, layer=20, branch="mlp")
    index = read(model / "model.safetensors.index.json")["weight_map"]
    key = "model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        up = shard.get_tensor(key)
    if up.shape != (8192, 256) or up.dtype != torch.bfloat16:
        raise ValueError("unexpected block-20 HC-up checkpoint descriptor")
    ranks = {}
    for rank in (0, 1):
        now, old = (r["ranks"][rank] for r in (current, baseline))
        if now["comparisons"] != old["comparisons"]:
            raise ValueError("block-20 taps changed the reference decoder or raw-logit behavior")
        layouts = [(item["step"], item["slot"], item["rows"]) for item in now["receipts"]]
        solo = boundaries(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            mixed = boundaries(observer, rank, step, slot)
            if solo.keys() != mixed.keys():
                raise ValueError("block-20 boundary coverage changed")
            changed = {site: [45 + i for i, (a, b) in enumerate(zip(values, mixed[site], strict=True)) if a != b]
                       for site, values in solo.items() if values != mixed[site]}
            differences.append(dict(step=step, slot=slot, rows=rows, different_sites=changed))
        projections = {}
        if {"mlp_hc20.norm", "mlp_hc20.down_packed", "mlp_hc20.silu", "mlp_hc20.up"} <= solo.keys():
            projections = {kind: compare_projection(observer, rank, layouts, kind, weight, family="hc20")
                           for kind, weight in (("down", packed), ("up", up))}
        ranks[rank] = dict(observed_sites=sorted(solo), differences=differences, projections=projections)
    return dict(ranks=ranks, exact_family_receipts=True, restored_stream=current["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.prior, args.model), indent=2))

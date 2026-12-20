"""Verify block-22 transition and expert arithmetic under the held-out tail controls."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_heldout_gdn8 import compare_projection
from assess_heldout_hc20 import family_receipts
from assess_heldout_qsa7_candidate import assess as verify
from assess_successor_stock_holdout import read
from assess_verifier_successor_shared3_reference import checkpoint_weight
from replay_qwen4_hc_projection import load_weight


def sites(observer, rank, step, slot):
    selected = {}
    for stem in ("layer22.", "gdn22.", "mlp_hc22.", "mlp22."):
        for path in observer.glob(f"heldout-{stem}*-rank-{rank}-step-{step:03}.json"):
            record = read(path)
            if (record["rank"], record["step"], record["slot"], len(record["sha256"])) != (
                rank, step, slot, 4
            ) or not record["site"].startswith(stem):
                raise ValueError("invalid held-out block-22 trace site or geometry")
            selected[record["site"]] = record["sha256"]
    required = {"layer22.hc_attention_return", "layer22.hc_mlp_input", "mlp_hc22.norm",
                "mlp_hc22.down_packed", "mlp_hc22.up", "mlp22.experts_output",
                "mlp22.routed_before_combine", "mlp22.shared_output"}
    if not required <= selected.keys():
        raise ValueError(f"incomplete block-22 trace {sorted(required - selected.keys())}")
    return selected


def assess(root, stock, prior, model):
    current, previous = [verify(path, stock) for path in (root, prior)]
    active, baseline = [p / "panel-1/observer" for p in (root, prior)]
    if family_receipts(active) != family_receipts(baseline):
        raise ValueError("block-22 trace changed the dense family receipts")
    packed, _ = load_weight(model, layer=22, branch="mlp")
    key = "model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight"
    index = read(model / "model.safetensors.index.json")["weight_map"]
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        up = shard.get_tensor(key)
    if up.shape != (8192, 256) or up.dtype != torch.bfloat16:
        raise ValueError("unexpected HC22 up descriptor")
    ranks = {}
    for rank in (0, 1):
        arm, old = [r["ranks"][rank] for r in (current, previous)]
        if arm["comparisons"] != old["comparisons"]:
            raise ValueError("block-22 trace changed decoder exits or verifier outputs")
        layouts = [(x["step"], x["slot"], x["rows"]) for x in arm["receipts"]]
        solo = sites(active, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = sites(active, rank, step, slot)
            if other.keys() != solo.keys():
                raise ValueError("held-out block-22 boundary coverage changed")
            changed = {key: [45 + i for i, (a, b) in enumerate(zip(values, other[key], strict=True)) if a != b]
                       for key, values in solo.items() if values != other[key]}
            differences.append(dict(step=step, slot=slot, rows=rows, different_sites=changed))
        families = {"mlp_hc22": {"down": packed, "up": up},
                    "moe22": {kind: checkpoint_weight(model, rank, kind, layer=22)
                              for kind in ("gate-up", "down", "gate")}}
        projections = {
            family: {kind: compare_projection(active, rank, layouts, kind, weight, family=family)
                     for kind, weight in weights.items()}
            for family, weights in families.items()
        }
        ranks[rank] = dict(observed_sites=sorted(solo), differences=differences, projections=projections)
    return dict(ranks=ranks, exact_family_receipts=True, restored_stream=current["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.prior, args.model), indent=2))

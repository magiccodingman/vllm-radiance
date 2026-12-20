"""Attribute candidate tail drift at the previously identified HC sites."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_gdn8 import compare_projection
from assess_heldout_hc20 import family_receipts
from assess_heldout_moe20 import grade_candidate
from assess_successor_stock_holdout import read
from replay_qwen4_hc_projection import load_weight

SITES = {21: "mlp", 27: "attn", 31: "attn"}


def observed(observer, rank, step, slot):
    sites = {}
    prefixes = ("hc_tail.", "layer21.", "gdn21.", "mlp21.", "layer27.", "layer31.")
    for prefix in prefixes:
        for path in observer.glob(f"heldout-{prefix}*-rank-{rank}-step-{step:03}.json"):
            item = read(path)
            if (item["rank"], item["step"], item["slot"], len(item["sha256"])) != (
                rank, step, slot, 4
            ) or not item["site"].startswith(prefix):
                raise ValueError("held-out HC tail tap lost its rank or placement")
            sites[item["site"]] = item["sha256"]
    expected = {"layer21.input", "layer21.hc_norm", "mlp21.experts_input",
                "mlp21.experts_output", "mlp21.routed_before_combine"}
    if not expected <= sites.keys():
        raise ValueError(f"missing block-21 boundaries {sorted(expected - sites.keys())}")
    return sites


def assess(root, stock, prior, pre_moe, model):
    candidate, control = [grade_candidate(path, stock, pre_moe) for path in (root, prior)]
    observer, previous = [path / "panel-1/observer" for path in (root, prior)]
    if family_receipts(observer) != family_receipts(previous):
        raise ValueError("HC tail taps changed the checked dense projection receipts")
    weights = {layer: load_weight(model, layer=layer, branch=branch)[0]
               for layer, branch in SITES.items()}
    for rank in (0, 1):
        out, old = [data["ranks"][rank] for data in (candidate, control)]
        if out["comparisons"] != old["comparisons"]:
            raise ValueError("HC tail taps changed the scoped block-20 candidate outcome")
        layouts = [(r["step"], r["slot"], r["rows"]) for r in out["receipts"]]
        solo = observed(observer, rank, *layouts[0][:2])
        comparisons = []
        for step, slot, rows in layouts[1:]:
            other = observed(observer, rank, step, slot)
            if other.keys() != solo.keys():
                raise ValueError("HC tail tap coverage differs by placement")
            changed = {site: [45 + i for i, (a, b) in enumerate(zip(values, other[site], strict=True)) if a != b]
                       for site, values in solo.items() if values != other[site]}
            comparisons.append(dict(step=step, slot=slot, rows=rows, different_sites=changed))
        out["hc_tail"] = dict(boundary_comparisons=comparisons, observed_sites=sorted(solo),
                              projections={layer: compare_projection(observer, rank, layouts, "down", weight,
                                                                     family=f"hc{layer}")
                                           for layer, weight in weights.items()
                                           if f"hc_tail.{layer}.down_packed" in solo})
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "pre_moe", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.prior, args.pre_moe, args.model), indent=2))

"""Separate shared and routed block-20 contributions on the held-out history."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_gdn8 import compare_projection
from assess_heldout_hc20 import family_receipts
from assess_heldout_qsa7_candidate import assess as verify
from assess_successor_stock_holdout import read
from assess_verifier_successor_shared3_reference import checkpoint_weight


def taps(observer, rank, step, slot):
    sites = {}
    for path in observer.glob(f"heldout-mlp20.*-rank-{rank}-step-{step:03}.json"):
        item = read(path)
        if (item["rank"], item["step"], item["slot"], len(item["sha256"])) != (rank, step, slot, 4):
            raise ValueError("MoE20 boundary has wrong rank or placement")
        sites[item["site"]] = item["sha256"]
    expected = {"mlp20.router.input", "mlp20.router.output", "mlp20.gate-up.input", "mlp20.gate-up.output",
                "mlp20.down.input", "mlp20.down.output", "mlp20.shared_output",
                "mlp20.routed_before_combine", "mlp20.experts_output"}
    if not expected <= sites.keys():
        raise ValueError(f"missing held-out expert taps {sorted(expected - sites.keys())}")
    return sites


def assess(root, stock, prior, model):
    current, baseline = [verify(path, stock) for path in (root, prior)]
    observer, previous = [p / "panel-1/observer" for p in (root, prior)]
    if family_receipts(observer) != family_receipts(previous):
        raise ValueError("expert trace changed the dense projection family receipts")
    ranks = {}
    for rank in (0, 1):
        now, old = (r["ranks"][rank] for r in (current, baseline))
        if now["comparisons"] != old["comparisons"]:
            raise ValueError("expert trace changed the prior decoder or verifier outcome")
        layouts = [(case["step"], case["slot"], case["rows"]) for case in now["receipts"]]
        solo = taps(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = taps(observer, rank, step, slot)
            if solo.keys() != other.keys():
                raise ValueError("held-out expert tap coverage changed")
            changed = {site: [45 + index for index, (a, b) in enumerate(zip(values, other[site], strict=True))
                              if a != b] for site, values in solo.items() if values != other[site]}
            differences.append(dict(step=step, rows=rows, slot=slot, different_sites=changed))
        projections = {
            kind: compare_projection(observer, rank, layouts, kind,
                                     checkpoint_weight(model, rank, kind, layer=20), family="moe20")
            for kind in ("gate-up", "down", "gate")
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

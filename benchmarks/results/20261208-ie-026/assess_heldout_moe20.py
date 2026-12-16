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


def grade_candidate(root, stock, prior):
    report, previous = [verify(path, stock) for path in (root, prior)]
    observer, old_observer = [path / "panel-1/observer" for path in (root, prior)]
    families, old_families = [family_receipts(path) for path in (observer, old_observer)]
    certificate = read(observer / "heldout-qsa7-reference.seal")["moe20"]
    for rank in (0, 1):
        current, old = [r["ranks"][rank] for r in (report, previous)]
        impacts = []
        preserved = ("router.input", "router.output", "gate-up.input", "gate-up.output",
                     "routed_before_combine", "experts_input")
        for new, earlier in zip(current["receipts"], old["receipts"], strict=True):
            step, slot, rows = (new[field] for field in ("step", "slot", "rows"))
            old_step = earlier["step"]
            if (rows, slot, new["output_sha256"]) != (
                earlier["rows"], earlier["slot"], earlier["output_sha256"]
            ):
                raise ValueError("shared expert intervention changed prior QSA7 or placement")
            for item in families.values():
                if item["rank"] != rank or item["step"] != step or item["layer"] > 20:
                    continue
                name = f"heldout-family-layer-{item['layer']}-{item['kind']}-rank-{rank}-step-{old_step:03}.json"
                adjusted = dict(item, step=old_step)
                if adjusted != old_families[name]:
                    raise ValueError("shared expert intervention changed the upstream projection family")
            actual = taps(observer, rank, step, slot)
            control = taps(old_observer, rank, old_step, slot)
            if any(actual[f"mlp20.{k}"] != control[f"mlp20.{k}"] for k in preserved):
                raise ValueError("shared expert intervention changed routing or the upstream stock projection")
            if rank == 1:
                receipt = read(observer / f"heldout-moe20-apply-rank-1-step-{step:03}.json")
                expected = dict(rank=1, step=step, slot=slot, rows=rows, position=45,
                                output_sha256=certificate["exact"], all_other_rows_exact=True)
                if any(receipt[k] != v for k, v in expected.items()):
                    raise ValueError("shared expert projection correction lost the certified scope")
                if actual["mlp20.gate-up.effective"][1:] != control["mlp20.gate-up.output"][1:]:
                    raise ValueError("shared expert projection correction changed other focal rows")
                impacts.append(receipt)
            elif (observer / f"heldout-moe20-apply-rank-0-step-{step:03}.json").exists():
                raise ValueError("staged shared expert path changed rank zero")
        current["moe20"] = impacts
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior"):
        parser.add_argument(field, type=Path)
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.candidate and args.model is None:
        parser.error("the independent stock reference requires a checkpoint")
    report = (grade_candidate(args.root, args.stock, args.prior) if args.candidate
              else assess(args.root, args.stock, args.prior, args.model))
    print(json.dumps(report, indent=2))

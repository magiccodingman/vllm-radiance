"""Certify the rank-zero shared gate/up intervention on block 21."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_hc20 import family_receipts
from assess_heldout_moe20 import grade_candidate
from assess_heldout_qsa7 import capture, certified_tiles, digest
from assess_successor_stock_holdout import read
from assess_verifier_successor_shared3_reference import checkpoint_weight


def assess(root, stock, prior, pre_moe, model):
    candidate, baseline = [grade_candidate(path, stock, pre_moe) for path in (root, prior)]
    observer, previous = [path / "panel-1/observer" for path in (root, prior)]
    actual_family, prior_family = [family_receipts(path) for path in (observer, previous)]
    rank = 0
    weight = checkpoint_weight(model, rank, "gate-up", layer=21)
    old = baseline["ranks"][rank]["receipts"]
    current = candidate["ranks"][rank]["receipts"]
    evidence = []
    for new, control in zip(current, old, strict=True):
        step, slot, rows = (new[k] for k in ("step", "slot", "rows"))
        old_step = control["step"]
        if (slot, rows, new["output_sha256"]) != (control["slot"], control["rows"], control["output_sha256"]):
            raise ValueError("shared21 candidate changed a required placement or earlier correction")
        for item in actual_family.values():
            if item["rank"] != rank or item["step"] != step or item["layer"] > 21:
                continue
            name = f"heldout-family-layer-{item['layer']}-{item['kind']}-rank-{rank}-step-{old_step:03}.json"
            if dict(item, step=old_step) != prior_family[name]:
                raise ValueError("the shared21 intervention changed an upstream dense-family receipt")
        _, frame = capture(observer, rank, step, slot, rows, digest(weight), family="moe21", kind="gate-up")
        tiles = list(certified_tiles(frame["input"].view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()))
        exact = np.concatenate([part for _, part, _ in tiles])
        packed = frame["stock"].view(torch.uint16).numpy().copy()
        stock_difference = int(np.count_nonzero(packed[2] != exact[2]))
        packed[2] = exact[2]
        receipt = read(observer / f"heldout-moe21-apply-rank-{rank}-step-{step:03}.json")
        expected = dict(rank=rank, step=step, slot=slot, rows=rows, position=47,
                        exact_sha256=hashlib.sha256(exact.tobytes()).hexdigest(),
                        effective_sha256=hashlib.sha256(packed.tobytes()).hexdigest(),
                        all_other_rows_exact=True)
        if any(receipt[key] != value for key, value in expected.items()):
            raise ValueError("shared21 live result or scope disagrees with the independent reference")
        for name in ("mlp21.router_logits", "mlp21.routed_before_combine", "mlp21.experts_input"):
            a = read(observer / f"heldout-{name}-rank-{rank}-step-{step:03}.json")
            b = read(previous / f"heldout-{name}-rank-{rank}-step-{old_step:03}.json")
            if a["sha256"] != b["sha256"]:
                raise ValueError(f"shared21 correction changed {name}")
        evidence.append(dict(receipt, stock_focal_word_differences=stock_difference))
    if list(observer.glob("heldout-moe21-apply-rank-1-*.json")):
        raise ValueError("shared21 correction changed rank one")
    candidate["moe21"] = evidence
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "pre_moe", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.prior, args.pre_moe, args.model), indent=2))

"""Grade the first held-out GDN block after the live QSA correction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_qsa7 import capture, certified_tiles
from assess_heldout_qsa7_candidate import assess as assess_predecessor
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import digest


def boundaries(observer, rank, step, slot):
    sites = {}
    prefixes = ("gdn8.", "layer8.", "exit.07.", "exit.08.")
    for path in observer.glob(f"heldout-*-rank-{rank}-step-{step:03}.json"):
        site = path.name.removeprefix("heldout-").rsplit("-rank-", 1)[0]
        if not site.startswith(prefixes):
            continue
        record = read(path)
        if (record["rank"], record["step"], record["slot"], record["site"], len(record["sha256"])) != (
            rank, step, slot, site, 4
        ):
            raise ValueError(f"invalid boundary receipt for {site}")
        sites[site] = record["sha256"]
    required = {"exit.07.block", "exit.07.residual", "exit.07.injection",
                "gdn8.qkvz_input", "gdn8.qkvz_raw", "gdn8.recurrent",
                "gdn8.normalized", "gdn8.projection_input", "gdn8.out_local",
                "gdn8.out_reduced", "layer8.attention_input", "layer8.attention_result",
                "layer8.mlp_result", "exit.08.block"}
    if not required <= sites.keys():
        raise ValueError(f"missing held-out GDN boundary taps {sorted(required - sites.keys())}")
    return sites


def compare_projection(observer, rank, layouts, kind, weight):
    identity, solo = capture(observer, rank, *layouts[0], digest(weight), family="gdn8", kind=kind)
    result = []
    for layout in layouts[1:]:
        other_identity, mixed = capture(observer, rank, *layout, digest(weight), family="gdn8", kind=kind)
        if other_identity != identity:
            raise ValueError("GDN comparator changed its authenticated verifier input")
        rows = []
        for index in range(4):
            x, y = [frame["input"][index:index + 1].view(torch.uint16).numpy() for frame in (solo, mixed)]
            a, b = [frame["stock"][index].view(torch.uint16).numpy() for frame in (solo, mixed)]
            equal_input = np.array_equal(x, y)
            record = dict(position=45 + index, equal_input=equal_input,
                          stock_differences=int(np.count_nonzero(a != b)))
            if equal_input:
                tiles = list(certified_tiles(x, weight.view(torch.uint16).numpy()))
                exact = np.concatenate([part for _, part, _ in tiles])[0]
                record.update(exact_vs_solo=int(np.count_nonzero(a != exact)),
                              exact_vs_mixed=int(np.count_nonzero(b != exact)))
            rows.append(record)
        result.append(dict(step=layout[0], slot=layout[1], rows=layout[2], comparison=rows))
    return result


def assess(root, stock, previous, model):
    current = assess_predecessor(root, stock)
    baseline = assess_predecessor(previous, stock)
    observer = root / "panel-1/observer"
    reports = {}
    for rank in (0, 1):
        now, old = [report["ranks"][rank] for report in (current, baseline)]
        if now["comparisons"] != old["comparisons"]:
            raise ValueError("GDN tap changed the guarded QSA predecessor result")
        layouts = [(c["step"], c["slot"], c["rows"]) for c in now["receipts"]]
        solo = boundaries(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = boundaries(observer, rank, step, slot)
            if other.keys() != solo.keys():
                raise ValueError("GDN trace site coverage differs")
            changed = {key: [45 + i for i, (a, b) in enumerate(zip(values, other[key], strict=True)) if a != b]
                       for key, values in solo.items() if values != other[key]}
            differences.append(dict(step=step, slot=slot, rows=rows, changed=changed))
        weights = dict(qkvz=checkpoint_weight(model, rank, layer=8),
                       out=out_weight(model, rank, layer=8, projection="linear_attn.out_proj"))
        reports[rank] = dict(
            boundary_differences=differences,
            projections={key: compare_projection(observer, rank, layouts, key, weight)
                         for key, weight in weights.items()},
        )
    return dict(ranks=reports, restored_stream=current["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "previous", "model"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.previous, args.model), indent=2))

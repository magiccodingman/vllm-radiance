"""Grade routed and shared block-one MLP boundaries after attention closure."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_dictionary_attn_hc1_candidate import assess as assess_attention
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_dictionary_hc import write_private
from assess_heldout_qsa7 import capture, certified_tiles
from assess_successor_stock_holdout import read
from assess_verifier_successor_shared3_reference import checkpoint_weight
from replay_qsa3_qkv import digest

PROJECTIONS = ("gate-up", "down", "gate")
STAGES = ("router_input", "router_logits", "topk_ids", "topk_weights", "experts_input",
          "gate-up.input", "gate-up.output", "down.input", "down.output", "gate.input",
          "gate.output", "shared_output", "routed_before_combine", "experts_output")
REQUIRED = set(STAGES) - {"topk_ids", "topk_weights"}


def assess(root, stock, gdn, hc, ple, frontier, attention, predecessor, checkpoint, *, plan=None):
    report = assess_attention(root, stock, gdn, hc, ple, frontier, attention)
    baseline = read(predecessor)
    for key in ("ranks", "sealed_placements", "block_one", "attn_hc1"):
        if json.loads(json.dumps(report[key])) != baseline[key]:
            raise ValueError(f"MLP capture changed the sealed attention {key}")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    certificate_cache = {}
    references = {}
    payloads = {}
    for rank in (0, 1):
        stages = []
        for step, slot, _ in placements:
            case = {site: fingerprint(observer, rank, step, slot, f"mlp1.{site}") for site in STAGES
                    if (observer / f"heldout-mlp1.{site}-rank-{rank}-step-{step:03}.json").is_file()}
            if not REQUIRED <= case.keys():
                raise ValueError(f"incomplete block-one MLP trace: {sorted(REQUIRED - case.keys())}")
            stages.append(case)
        solo = stages[0]
        comparisons = []
        for (step, slot, rows), case in zip(placements, stages, strict=True):
            if case.keys() != solo.keys():
                raise ValueError("block-one MLP captures disagree on the available sites")
            comparisons.append(dict(step=step, slot=slot, rows=rows, changes={
                site: [46 + i for i, (a, b) in enumerate(zip(solo[site], case[site], strict=True)) if a != b]
                for site in STAGES if site in case and case[site] != solo[site]
            }))
        projections = {}
        for kind in PROJECTIONS:
            weight = checkpoint_weight(checkpoint, rank, kind, layer=1)
            weight_sha = digest(weight)
            frames = [capture(observer, rank, *layout, weight_sha, family="mlp1", kind=kind)
                      for layout in placements]
            if any(opening != frames[0][0] for opening, _ in frames):
                raise ValueError("shared projection capture changed the authenticated packet identity")
            _, base = frames[0]
            base_input = base["input"].view(torch.uint16).numpy()
            base_stock = base["stock"].view(torch.uint16).numpy()
            cases = []
            for (step, slot, rows), (_, frame) in zip(placements, frames, strict=True):
                input_words = frame["input"].view(torch.uint16).numpy()
                stock_words = frame["stock"].view(torch.uint16).numpy()
                input_sha = digest(frame["input"])
                key = weight_sha, input_sha
                if key not in certificate_cache:
                    parts = list(certified_tiles(input_words, weight.view(torch.uint16).numpy()))
                    certificate_cache[key] = np.concatenate([words for _, words, _ in parts])
                exact = certificate_cache[key]
                cases.append(dict(step=step, slot=slot, rows=rows, input_sha256=input_sha,
                                  stock_sha256=digest(frame["stock"]),
                                  exact_sha256=digest(torch.from_numpy(exact.copy()).view(torch.bfloat16)),
                                  input_rows_exact=np.all(input_words == base_input, axis=1).tolist(),
                                  stock_vs_solo=np.count_nonzero(stock_words != base_stock, axis=1).tolist(),
                                  stock_vs_exact=np.count_nonzero(stock_words != exact, axis=1).tolist(),
                                  certified_words=exact.size))
            projections[kind] = dict(weight_sha256=weight_sha, cases=cases)
            if plan is not None and kind == "gate-up":
                inputs = cases[0]["input_sha256"]
                if any(case["input_sha256"] != inputs for case in cases):
                    raise ValueError("shared gate/up repair requires the same authenticated inputs")
                mixed = [case["stock_vs_solo"] for case in cases[1:3]]
                if mixed[0] != mixed[1] or any(cases[3]["stock_vs_solo"]):
                    raise ValueError("placement-dependent low-rank difference was not reproducible")
                mask = [i for i, count in enumerate(mixed[0]) if count]
                if not mask:
                    raise ValueError("shared gate/up placement has no observed difference to repair")
                reference = certificate_cache[weight_sha, inputs]
                payloads[rank] = reference.tobytes()
                references[rank] = dict(
                    witness=frames[0][0], input_sha256=inputs, weight_sha256=weight_sha,
                    exact_sha256=cases[0]["exact_sha256"], row_mask=mask,
                    stock_by_step={str(placement["control_step"]): case["stock_sha256"]
                                   for placement, case in zip(report["sealed_placements"], cases, strict=True)},
                )
        result[rank] = dict(available_sites=list(solo), comparisons=comparisons, projections=projections)
    if plan is not None:
        plan.mkdir(mode=0o700)
        for rank, raw in payloads.items():
            write_private(plan / f"mlp1-rank-{rank}.raw", raw)
        write_private(plan / "mlp1-reference.json", json.dumps(references, sort_keys=True).encode())
    return dict(ranks=result, sealed_placements=report["sealed_placements"],
                restored_stream=report["restored_stream"],
                observer_off_positions_exact=report["observer_off_positions_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier", "attention", "predecessor", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.ple,
                            args.frontier, args.attention, args.predecessor, args.checkpoint, plan=args.plan), indent=2))

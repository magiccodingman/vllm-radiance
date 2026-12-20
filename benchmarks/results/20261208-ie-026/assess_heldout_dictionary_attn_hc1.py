"""Certify both attention HyperConnection projections on the sealed C# panel."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_hc import differences, write_private
from assess_heldout_dictionary_ple_candidate import assess as assess_ple, assessed_placements
from assess_heldout_qsa7 import capture, certified_tiles
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest
from replay_qwen4_hc_projection import load_weight


def count_regions(left, right, kind):
    if kind == "down":
        return differences(left, right)
    return dict(gate=np.count_nonzero(left != right, axis=1).tolist())


def assess(root, stock, gdn, hc, ple, frontier, predecessor, checkpoint, *, plan=None, coalescing=False):
    upstream = assess_ple(root, stock, gdn, hc, ple, frontier, coalescing=coalescing)
    frozen = read(predecessor)
    for arm in ("ranks", "block_one") if coalescing else ("ranks", "block_one", "sealed_placements"):
        if json.loads(json.dumps(upstream[arm])) != frozen[arm]:
            raise ValueError(f"attention HC instrumentation changed the sealed {arm}")
    observer = root / "panel-1/observer"
    placements = COALESCING_PLACEMENTS if coalescing else assessed_placements(observer)[0]
    packed, components = load_weight(checkpoint, layer=1, branch="attn")
    index = read(checkpoint / "model.safetensors.index.json")["weight_map"]
    name = "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight"
    with safe_open(checkpoint / index[name], framework="pt", device="cpu") as shard:
        up = shard.get_tensor(name)
    if up.shape != (8192, 256) or up.dtype != torch.bfloat16:
        raise ValueError("unexpected attention HC-up checkpoint weight")
    results = {}
    certificate_cache = {}
    plan_rows = {}
    plan_cells = {}
    focal_row = 3 if coalescing else 2
    for rank in (0, 1):
        report = {}
        for kind, weight in (("down", packed), ("up", up)):
            weight_sha = digest(weight)
            frames = [capture(observer, rank, *placement, weight_sha, family="attn-hc1", kind=kind)
                      for placement in placements]
            if any(identity != frames[0][0] for identity, _ in frames):
                raise ValueError("attention HC capture changed the authenticated focal input history")
            solo = frames[0][1]
            cases = []
            solo_stock = solo["stock"].view(torch.uint16).numpy()
            solo_input = solo["input"].view(torch.uint16).numpy()
            for (step, slot, rows), (_, frame) in zip(placements, frames, strict=True):
                stock_words = frame["stock"].view(torch.uint16).numpy()
                input_words = frame["input"].view(torch.uint16).numpy()
                input_sha = digest(frame["input"])
                key = weight_sha, input_sha
                if key not in certificate_cache:
                    tiles = list(certified_tiles(input_words, weight.view(torch.uint16).numpy()))
                    certificate_cache[key] = np.concatenate([part for _, part, _ in tiles]), sum(
                        count for _, _, count in tiles
                    )
                exact, fallbacks = certificate_cache[key]
                cases.append(dict(
                    step=step, slot=slot, rows=rows, input_sha256=input_sha,
                    stock_sha256=digest(frame["stock"]),
                    exact_sha256=digest(torch.from_numpy(exact.copy()).view(torch.bfloat16)),
                    input_rows_equal=np.all(input_words == solo_input, axis=1).tolist(),
                    stock_vs_solo=count_regions(stock_words, solo_stock, kind),
                    stock_vs_exact=count_regions(stock_words, exact, kind),
                    certified_words=exact.size, integer_fallbacks=fallbacks,
                ))
            report[kind] = dict(weight_sha256=weight_sha, cases=cases)
            if plan is not None and kind == "down":
                if not all(case["input_rows_equal"] == [True] * 4 for case in cases):
                    raise ValueError("canonical down projection requires matched operands")
                for case in cases:
                    diff = case["stock_vs_solo"]
                    if (any(diff["injection"]) or any(diff["padding"])
                            or any(diff["low_rank"][row] for row in range(4) if row != focal_row)):
                        raise ValueError("unexpected stock drift outside the sealed low-rank row")
                exact, _ = certificate_cache[weight_sha, cases[0]["input_sha256"]]
                plan_rows[rank] = exact.tobytes()
                plan_cells[rank] = dict(
                    witness=frames[0][0], input_sha256=cases[0]["input_sha256"],
                    weight_sha256=weight_sha, exact_sha256=cases[0]["exact_sha256"],
                    stock_by_step={
                        str(case["step"] if coalescing else upstream["sealed_placements"][i]["control_step"]):
                        case["stock_sha256"] for i, case in enumerate(cases)
                    },
                )
        states = [fingerprint(observer, rank, step, slot, "attn_hc1.mix_input")
                  for step, slot, _ in placements]
        report["mix_input_equal_across_placements"] = all(item == states[0] for item in states)
        results[rank] = report
    if plan is not None:
        if not any(case["stock_vs_solo"]["low_rank"][focal_row] for arm in results.values()
                   for case in arm["down"]["cases"][1:3]):
            raise ValueError("the scoped low-rank projection has no stock drift to test")
        plan.mkdir(mode=0o700)
        for rank, raw in plan_rows.items():
            write_private(plan / f"attn-hc1-rank-{rank}.raw", raw)
        write_private(plan / "attn-hc1-reference.json", json.dumps(plan_cells, sort_keys=True).encode())
    return dict(ranks=results, checkpoint_components=components,
                sealed_placements=upstream.get("sealed_placements"), restored_stream=upstream["restored_stream"],
                observer_off_positions_exact=upstream["observer_off_positions_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier", "predecessor", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--coalescing", action="store_true",
                        help="Use the coalescing witness; pass - for hc")
    args = parser.parse_args()
    if args.coalescing and args.hc != Path("-"):
        parser.error("coalescing uses the two-rank GDN control")
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.ple,
                            args.frontier, args.predecessor, args.checkpoint, plan=args.plan, coalescing=args.coalescing), indent=2))

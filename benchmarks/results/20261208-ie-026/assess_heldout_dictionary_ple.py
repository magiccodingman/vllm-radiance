"""Certify the C# block-one packed PLE projection across admitted placements."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_dictionary_block1 import assess as assess_frontier, trace_block_one
from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS, PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import assess as assess_gdn
from assess_heldout_qsa7 import capture, certified_tiles
from assess_ple_kv_reference import checkpoint_weight
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest


def assess(root, stock, gdn, hc, predecessor, frontier, checkpoint, plan=None, *, coalescing=False):
    placements = COALESCING_PLACEMENTS if coalescing else PLACEMENTS
    if coalescing:
        current = assess_gdn(root, stock, gdn, placements=placements, coalescing=True)
        if json.loads(json.dumps(current["ranks"])) != read(predecessor)["ranks"]:
            raise ValueError("PLE operand capture changed the sealed GDN causal result")
        current = trace_block_one(root, current, placements=placements, first_position=32)
    else:
        current = assess_frontier(root, stock, gdn, hc, predecessor)
    frozen = read(frontier)
    if json.loads(json.dumps(current["block_one"])) != frozen["block_one"]:
        raise ValueError("PLE operand capture changed the established frontier")
    weight = torch.cat([checkpoint_weight(checkpoint, name, width)
                        for name, width in (("key", 8192), ("value", 2048))])
    weight_sha = digest(weight)
    observer = root / "panel-1/observer"
    results = {}
    manifests = {}
    if plan is not None:
        from assess_heldout_dictionary_hc import write_private

        plan.mkdir(mode=0o700)
    for rank in (0, 1):
        frames = [capture(observer, rank, *layout, weight_sha, family="ple1", kind="kv")
                  for layout in placements]
        identity, solo = frames[0]
        input_sha = digest(solo["input"])
        if any(opening != identity or digest(frame["input"]) != input_sha for opening, frame in frames):
            raise ValueError("PLE reference lost identical authenticated input rows")
        tiles = list(certified_tiles(solo["input"].view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()))
        exact = np.concatenate([part for _, part, _ in tiles])
        exact_sha = digest(torch.from_numpy(exact.copy()).view(torch.bfloat16))
        solo_words = solo["stock"].view(torch.uint16).numpy()
        cases = []
        for (step, slot, rows), (_, frame) in zip(placements, frames, strict=True):
            actual = frame["stock"].view(torch.uint16).numpy()
            cases.append(dict(step=step, slot=slot, rows=rows, stock_sha256=digest(frame["stock"]),
                              stock_vs_solo=counts(actual, solo_words), stock_vs_exact=counts(actual, exact)))
        results[rank] = dict(input_sha256=input_sha, weight_sha256=weight_sha, exact_sha256=exact_sha,
                             certified_words=exact.size, integer_fallbacks=sum(count for _, _, count in tiles),
                             cases=cases)
        if plan is not None:
            manifests[rank] = dict(witness=identity, input_sha256=input_sha, weight_sha256=weight_sha,
                                   exact_sha256=exact_sha, stock_by_step={
                                       str(case["step"]): case["stock_sha256"] for case in cases
                                   })
            write_private(plan / f"ple1-rank-{rank}.raw", exact.tobytes())
    if plan is not None:
        write_private(plan / "ple1-reference.json", json.dumps(manifests, sort_keys=True).encode())
    return dict(ranks=results, restored_stream=current["restored_stream"],
                observer_off_positions_exact=current["observer_off_positions_exact"])


def counts(actual, reference):
    return dict(key=np.count_nonzero(actual[:, :8192] != reference[:, :8192], axis=1).tolist(),
                value=np.count_nonzero(actual[:, 8192:] != reference[:, 8192:], axis=1).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "predecessor", "frontier", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--coalescing", action="store_true",
                        help="Use the coalescing GDN causal predecessor; pass - for hc")
    args = parser.parse_args()
    if args.coalescing and args.hc != Path("-"):
        parser.error("the coalescing replay uses the two-rank GDN intervention only")
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.predecessor,
                            args.frontier, args.checkpoint, args.plan, coalescing=args.coalescing), indent=2))

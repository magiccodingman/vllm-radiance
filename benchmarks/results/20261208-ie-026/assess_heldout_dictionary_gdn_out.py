"""Independently certify the rank-local GDN output projection on the C# panel."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS, PLACEMENTS, assess as assess_gdn
from assess_heldout_qsa7 import capture, certified_tiles
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from replay_qsa3_qkv import digest


def assess(root, stock, predecessor, frontier, gdn, checkpoint, *, plan=None, coalescing=False):
    report = assess_gdn(root, stock, predecessor, frontier, coalescing=coalescing)
    historic = read(gdn)["block_zero_gdn"] if gdn is not None else None
    if historic is not None and json.loads(json.dumps(report["block_zero_gdn"])) != historic:
        raise ValueError("operand capture changed the frozen GDN boundaries or native reads")
    if plan is not None:
        plan.mkdir(mode=0o700)
    observer = root / "panel-1/observer"
    for rank, cases in report["block_zero_gdn"].items():
        weight = out_weight(checkpoint, rank, layer=0, projection="linear_attn.out_proj")
        weight_sha = digest(weight)
        frames = [capture(observer, rank, *layout, weight_sha, family="gdn0", kind="out")
                  for layout in (COALESCING_PLACEMENTS if coalescing else PLACEMENTS)]
        reference = frames[0][1]
        inputs = reference["input"].view(torch.uint16).numpy()
        exact_parts = list(certified_tiles(inputs, weight.view(torch.uint16).numpy()))
        exact = np.concatenate([part for _, part, _ in exact_parts], axis=0)
        exact_tensor = torch.from_numpy(exact.copy()).view(torch.bfloat16)
        for case, (opening, frame) in zip(cases, frames, strict=True):
            if opening != case["opening"] or digest(frame["input"]) != digest(reference["input"]):
                raise ValueError("projection output comparison lost identical authenticated operands")
            for site in ("projection_input", "out_local", "out_reduced"):
                name = f"gdn0.{site}"
                result = read(observer / f"heldout-{name}-rank-{rank}-step-{case['step']:03}.json")
                hashes = result["sha256"]
                expected = dict(rank=rank, step=case["step"], slot=case["slot"], site=name, sha256=hashes)
                if result != expected or len(hashes) != 4:
                    raise ValueError("projection receipt changed focal identity")
                case.setdefault("projection_receipts", {})[site] = result["sha256"]
            native = frame["stock"].view(torch.uint16).numpy()
            prior = reference["stock"].view(torch.uint16).numpy()
            case["independent_projection"] = dict(
                weight_sha256=weight_sha, input_sha256=digest(frame["input"]),
                stock_sha256=digest(frame["stock"]), exact_sha256=digest(exact_tensor),
                certified_words=exact.size, stock_vs_solo=np.count_nonzero(native != prior, axis=1).tolist(),
                stock_vs_exact=np.count_nonzero(native != exact, axis=1).tolist(),
            )
        if plan is not None and (coalescing or rank == 0):
            prefix = f"gdn0-exact-rank-{rank}" if coalescing else "gdn0-exact"
            manifest = dict(
                weight_sha256=weight_sha, input_sha256=digest(reference["input"]),
                exact_sha256=digest(exact_tensor),
                stock_by_step={str(case["step"]): case["independent_projection"]["stock_sha256"] for case in cases},
                witness=cases[0]["opening"], positions=[32, 33, 34, 35] if coalescing else [46, 49],
            )
            for name, data in ((f"{prefix}.raw", exact.tobytes()),
                               (f"{prefix}.json", json.dumps(manifest, sort_keys=True).encode())):
                fd = os.open(plan / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
        if any(case["projection_receipts"]["out_reduced"] != case["sites"]["projection_out"] for case in cases):
            raise ValueError("reduced projection does not match the traced GDN return")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "predecessor", "frontier", "gdn", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--coalescing", action="store_true",
                        help="Use the coalescing controls; pass - for gdn when tracing state and operands together")
    args = parser.parse_args()
    if args.gdn == Path("-") and not args.coalescing:
        parser.error("the dictionary witness requires its frozen GDN reference")
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.predecessor, args.frontier, None if args.gdn == Path("-") else args.gdn,
                            args.checkpoint, plan=args.plan, coalescing=args.coalescing), indent=2))

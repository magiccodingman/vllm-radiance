"""Certify the packed layer-2 GDN projection with the sealed natural verifier history."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_gdn29_packed_reference import PARTS, error_envelope
from assess_heldout_dictionary_block2 import assess as assess_frontier
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def assess(root, checkpoint, frontier_receipt, predecessors):
    frontier = assess_frontier(root, *predecessors)
    frozen = read(frontier_receipt)
    for key in ("block_two", "sealed_placements", "verifier", "observer_off_positions_exact"):
        if json.loads(json.dumps(frontier[key])) != frozen[key]:
            raise ValueError(f"packed QKVZ capture changed the sealed {key} receipt")

    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    ranks = {}
    for rank in (0, 1):
        weight = checkpoint_weight(checkpoint, rank, layer=2)
        weight_digest = sha(weight)
        cases = []
        for step, slot, rows in placements:
            _, frame = capture(observer, rank, step, slot, rows, weight_digest, family="gdn2", kind="qkvz")
            for site, operand in (
                ("layer2.attention_input", frame["input"]),
                ("gdn.qkv", frame["stock"][:, PARTS["qkv"]]),
                ("gdn.z", frame["stock"][:, PARTS["z"]]),
            ):
                if [sha(row) for row in operand] != fingerprint(observer, rank, step, slot, site):
                    raise ValueError(f"packed projection does not reproduce observed {site}")
            cases.append(frame)
        solo = cases[0]
        if any(differing(solo["input"], frame["input"]) for frame in cases):
            raise ValueError("packed projection inputs differ across sealed placements")
        exact, accounting = certify_tiled_fp64_bf16_projection(solo["input"], weight)
        comparisons = []
        for (step, slot, rows), frame in zip(placements, cases, strict=True):
            stock = frame["stock"]
            counts = {}
            for part, section in PARTS.items():
                counts[part] = [
                    dict(position=46 + row,
                         stock_vs_solo=differing(stock[row, section], solo["stock"][row, section]),
                         stock_vs_exact=differing(stock[row, section], exact[row, section]))
                    for row in range(4)
                ]
            comparisons.append(dict(step=step, slot=slot, rows=rows, stock_sha256=sha(stock),
                                    differences=counts, reference_error=error_envelope(stock, exact)))
        ranks[rank] = dict(weight_sha256=weight_digest, input_sha256=sha(solo["input"]),
                           exact_sha256=sha(exact), certified_words=sum(a["words"] for a in accounting),
                           exact_rational_checks=sum(a["exact_rational_checks"] for a in accounting),
                           comparisons=comparisons)
    return dict(ranks=ranks, frontier_receipt_sha256=hashlib.sha256(
                    frontier_receipt.read_bytes()).hexdigest(),
                sealed_placements=frontier["sealed_placements"], restored_stream=frontier["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "checkpoint", "frontier_receipt"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("predecessors", nargs=9, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.checkpoint, args.frontier_receipt, args.predecessors), indent=2))

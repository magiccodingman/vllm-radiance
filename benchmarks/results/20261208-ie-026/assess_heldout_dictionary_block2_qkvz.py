"""Certify the packed layer-2 GDN projection with the sealed natural verifier history."""

import argparse
import hashlib
import json
import os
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


def assess(root, checkpoint, frontier_receipt, predecessors, *, plan=None, candidate=None):
    frontier = assess_frontier(root, *predecessors, allow_downstream_change=candidate is not None)
    frozen = read(frontier_receipt)
    for key in ("block_two", "sealed_placements", "verifier", "observer_off_positions_exact"):
        if candidate is not None and key in {"block_two", "verifier"}:
            continue
        if json.loads(json.dumps(frontier[key])) != frozen[key]:
            raise ValueError(f"packed QKVZ capture changed the sealed {key} receipt")

    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    ranks = {}
    cells = {}
    for rank in (0, 1):
        weight = checkpoint_weight(checkpoint, rank, layer=2)
        weight_digest = sha(weight)
        cases = []
        for step, slot, rows in placements:
            _, frame = capture(observer, rank, step, slot, rows, weight_digest, family="gdn2", kind="qkvz")
            for site, operand in (
                ("layer2.attention_input", frame["input"]),
                ("gdn.qkv" if candidate is None else "gdn.qkv_stock", frame["stock"][:, PARTS["qkv"]]),
                ("gdn.z", frame["stock"][:, PARTS["z"]]),
            ):
                if [sha(row) for row in operand] != fingerprint(observer, rank, step, slot, site):
                    raise ValueError(f"packed projection does not reproduce observed {site}")
            cases.append(frame)
        solo = cases[0]
        if any(differing(solo["input"], frame["input"]) for frame in cases):
            raise ValueError("packed projection inputs differ across sealed placements")
        exact, accounting = certify_tiled_fp64_bf16_projection(solo["input"], weight)
        exact_qkv = exact[:, PARTS["qkv"]].contiguous()
        raw = exact_qkv.view(torch.uint8).numpy().tobytes()
        exact_rows = [sha(row) for row in exact_qkv]
        if plan is not None:
            with open(plan / f"gdn2-rank-{rank}.raw", "xb", opener=private_open) as stream:
                stream.write(raw)
        comparisons = []
        for (step, slot, rows), frame in zip(placements, cases, strict=True):
            stock = frame["stock"]
            if candidate is not None:
                live = frontier["block_two"][rank][len(comparisons)]
                old = frozen["block_two"][str(rank)][len(comparisons)]
                for site, expected in old["sites"].items():
                    if site == "gdn.qkv":
                        break
                    if live["sites"][site] != expected:
                        raise ValueError(f"QKV intervention changed upstream {site}")
                observed = fingerprint(observer, rank, step, slot, "gdn.qkv")
                receipt = read(observer / f"dictionary-gdn2-rank-{rank}-step-{step:03}.json")
                if observed != exact_rows or receipt != dict(step=step, slot=slot, rows=rows,
                                                             qkv_sha256=sha(exact_qkv), preserved=True):
                    raise ValueError("QKV substitution failed focal, Z or peer boundary gate")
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
        cells[str(rank)] = dict(weight_sha256=weight_digest, input_sha256=sha(solo["input"]),
                                qkv_sha256=sha(exact_qkv),
                                stock_by_step={str(c["step"]): c["stock_sha256"] for c in comparisons})
        ranks[rank] = dict(weight_sha256=weight_digest, input_sha256=sha(solo["input"]),
                           exact_sha256=sha(exact), certified_words=sum(a["words"] for a in accounting),
                           exact_rational_checks=sum(a["exact_rational_checks"] for a in accounting),
                           comparisons=comparisons)
    if plan is not None:
        with open(plan / "gdn2-reference.json", "x", opener=private_open) as stream:
            json.dump(cells, stream, sort_keys=True)
    result = dict(ranks=ranks, frontier_receipt_sha256=hashlib.sha256(
                    frontier_receipt.read_bytes()).hexdigest(),
                sealed_placements=frontier["sealed_placements"], restored_stream=frontier["restored_stream"])
    if candidate is not None:
        if json.loads(json.dumps(ranks)) != read(candidate)["ranks"]:
            raise ValueError("QKV intervention changed the independently graded stock arithmetic")
        result["frontier"] = {
            rank: [dict(step=case["step"], differences=case["differences"]) for case in cases]
            for rank, cases in frontier["block_two"].items()
        }
        result["verifier"] = frontier["verifier"]
        result["raw_logits_sha256"] = {
            rank: [
                read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")["hashes"]["target_logits"]
                for step, _, _ in placements
            ]
            for rank in (0, 1)
        }
        if any(rows[0] != rows[-1] for rows in result["raw_logits_sha256"].values()):
            raise ValueError("QKV candidate lost exact solo raw-logit repeatability")
    return result


def private_open(path, flags):
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "checkpoint", "frontier_receipt"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("predecessors", nargs=9, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", type=Path)
    modes.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.checkpoint, args.frontier_receipt, args.predecessors,
                            plan=args.plan, candidate=args.candidate), indent=2))

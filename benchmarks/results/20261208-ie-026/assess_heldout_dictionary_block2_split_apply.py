"""Grade the separate convolution-history and output-GEMM substitutions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_block2_qkv_partial import assess as assess_qkv
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read


def assess(root, stock, checkpoint, frontier, split, *, verified_frontier=None):
    report = assess_qkv(root, stock, checkpoint, frontier, require_state_change=False)
    before = read(split)
    if not all(case["frozen_native_state_exact"]
               for cases in report["ranks"].values() for case in cases[:2]):
        raise ValueError("split causal bracket lost frozen state coordinates at the first matched pair")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    payload = (observer / "gdn2-out-reference.raw").read_bytes()
    output = before["rank_one_output"]
    if len(payload) != 4 * 2048 * 2 or hashlib.sha256(payload).hexdigest() != output["exact_sha256"]:
        raise ValueError("output payload does not match the independently rounded certificate")
    expected = [hashlib.sha256(payload[index:index + 4096]).hexdigest() for index in range(0, len(payload), 4096)]
    history = before["rank_zero_history"]
    for index, (step, slot, rows) in enumerate(placements):
        rank_one = read(observer / f"dictionary-gdn2-out-apply-step-{step:03}.json")
        if (rank_one != dict(step=step, slot=slot, rows=rows, peers_exact=True, exact_sha256=output["exact_sha256"])
                or fingerprint(observer, 1, step, slot, "gdn.out_replayed") != expected):
            raise ValueError("rank-one live output differs from the CPU-certified focal rows")
        rank_zero = read(observer / f"dictionary-gdn2-history-step-{step:03}.json")
        old = history["receipts"][index]
        if any(rank_zero[key] != old[key] for key in ("slot", "window", "history_sha256")):
            raise ValueError("rank-zero original consumed history changed")
        path = observer / f"dictionary-gdn2-history-apply-step-{step:03}.json"
        if rows == 4:
            if path.exists():
                raise ValueError("rank-zero solo history control was altered")
        else:
            effective = fingerprint(observer, 0, step, slot, "gdn.conv")
            if read(path) != dict(step=step, slot=slot, stock_shadow_exact=True, peer_exact=True,
                                  history_words=2, effective=effective):
                raise ValueError("rank-zero history intervention lost stock or peer fidelity")
    report["rank_one_certified_output_sha256"] = output["exact_sha256"]
    report["rank_zero_two_word_intervention"] = True
    for rank, cases in report["ranks"].items():
        for case, prior in zip(cases, before["predecessor"]["ranks"][str(rank)], strict=True):
            if case["accepted_wire_exact_vs_solo"] != prior["accepted_wire_exact_vs_solo"]:
                raise ValueError("split causal bracket changed accepted output")
        if cases[0]["target_logits_sha256"] != cases[-1]["target_logits_sha256"]:
            raise ValueError("split causal bracket changed solo repeatability")
    if verified_frontier is not None:
        full = read(verified_frontier)
        if not full["observer_off_positions_exact"] or full["restored_stream"] != report["restored_stream"]:
            raise ValueError("full predecessor grader disagrees with the split receipt")
        for rank, cases in report["ranks"].items():
            full_cases = full["verifier"][str(rank)]
            if not all(case["frozen_native_state_exact"] for case in cases):
                raise ValueError("full predecessor grader requires every frozen native state identity")
            for case, verified in zip(cases[1:], full_cases, strict=True):
                if (case["step"], case["accepted_wire_exact_vs_solo"]) != (
                    verified["step"], verified["accepted_wire_exact"]
                ) or (case["target_logits_sha256"] == cases[0]["target_logits_sha256"]) != verified["raw_target_logits_exact"]:
                    raise ValueError("independent full grader disagrees with the split verifier evidence")
        report["all_four_predecessor_controls_exact"] = True
        report["full_frontier_sha256"] = hashlib.sha256(verified_frontier.read_bytes()).hexdigest()
        report["full_gate_passed"] = all(
            case["raw_target_logits_exact"] and case["accepted_wire_exact"]
            for cases in full["verifier"].values() for case in cases
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "stock", "checkpoint", "frontier", "split"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--verified-frontier", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.checkpoint, args.frontier, args.split,
                            verified_frontier=args.verified_frontier), indent=2))

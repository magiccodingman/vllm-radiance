"""Preserve partial QKV evidence when native physical state identities change."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_gdn import inspect_case
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, sha


def assess(root, control, checkpoint, frontier, *, require_state_change=True):
    if (root / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("partial report requires a finished and restored panel")
    stream = read(root / "restored-stream.json")
    if not all(stream[key] for key in ("done", "content_chunks", "finish_events")):
        raise ValueError("partial report requires a successful restored stream")
    for wave in ("off-before", "off-after"):
        name = f"panel-1/{wave}-positions.json"
        if (root / name).read_bytes() != (control / name).read_bytes():
            raise ValueError("candidate altered observer-off positions")
    old, new = (path / "panel-1/observer" for path in (control, root))
    original, original_roles = assessed_placements(old)
    observed, observed_roles = assessed_placements(new)
    roles = ("control_step", "slot", "rows")
    if any(any(a[key] != b[key] for key in roles)
           for a, b in zip(original_roles, observed_roles, strict=True)):
        raise ValueError("candidate changed an authenticated focal or peer role")
    frozen = read(frontier)
    result = {}
    for rank in (0, 1):
        weight = checkpoint_weight(checkpoint, rank, layer=2)
        weight_hash = sha(weight)
        rank_cases = []
        reference = None
        for index, (before, after) in enumerate(zip(original, observed, strict=True)):
            step, slot, rows = after
            a, b = (inspect_case(folder, rank, *layout) for folder, layout in ((old, before), (new, after)))
            if a["opening"] != b["opening"] or a["sites"] != b["sites"]:
                raise ValueError("candidate changed block-zero admission or arithmetic")
            if set(a["state"]) != set(b["state"]):
                raise ValueError("candidate changed native state receipt coverage")
            state_changes = [key for key in a["state"] if a["state"][key] != b["state"][key]]
            _, stock = capture(old, rank, *before, weight_hash, family="gdn2", kind="qkvz")
            _, live = capture(new, rank, *after, weight_hash, family="gdn2", kind="qkvz")
            if any(sha(stock[key]) != sha(live[key]) for key in stock):
                raise ValueError("candidate changed captured stock projection operands or output")
            if reference is None:
                reference, _ = certify_tiled_fp64_bf16_projection(live["input"], weight)
                reference = reference[:, :4096]
                input_hash = sha(live["input"])
            if sha(live["input"]) != input_hash:
                raise ValueError("candidate changed the certified reference input")
            receipt = read(new / f"dictionary-gdn2-rank-{rank}-step-{step:03}.json")
            if receipt != dict(step=step, slot=slot, rows=rows, qkv_sha256=sha(reference), preserved=True):
                raise ValueError("candidate changed Z or peers, or missed the CPU reference")
            if fingerprint(new, rank, step, slot, "gdn.qkv") != [sha(row) for row in reference]:
                raise ValueError("candidate QKV differs from certified rows")
            sites = list(frozen["block_two"][str(rank)][index]["sites"])
            hashes = {site: fingerprint(new, rank, step, slot, site) for site in sites}
            logits = read(new / f"target-verifier-rank-{rank}-step-{step:03}.json")
            rank_cases.append(dict(control_step=before[0], step=step, slot=slot, rows=rows,
                                   state_changes=state_changes, frozen_native_state_exact=not state_changes,
                                   target_logits_sha256=logits["hashes"]["target_logits"],
                                   wire={key: logits[key] for key in ("sampled_count", "rejected_count",
                                                                      "accepted_wire_hmac")},
                                   hashes=hashes))
        solo = rank_cases[0]["hashes"].copy()
        solo_wire = rank_cases[0]["wire"].copy()
        for case in rank_cases:
            hashes = case.pop("hashes")
            case["differences_vs_solo"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(solo[site], words, strict=True)) if a != b]
                for site, words in hashes.items() if words != solo[site]
            }
            case["accepted_wire_exact_vs_solo"] = case.pop("wire") == solo_wire
        result[rank] = rank_cases
    if require_state_change and all(case["frozen_native_state_exact"] for cases in result.values() for case in cases):
        raise ValueError("use the full grader when all native state controls match")
    return dict(full_gate_passed=False, observer_off_positions_exact=True, restored_stream=stream, ranks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "checkpoint", "frontier"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.control, args.checkpoint, args.frontier), indent=2))

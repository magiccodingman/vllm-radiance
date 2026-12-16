"""Grade the bounded canonical block-four QKV serving intervention."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_token44_convolution import read_convolution, read_projection
from assess_heldout_token45_producer import assess as assess_producer, read_state
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


def assess(root, control):
    evidence = assess_producer(root, control)
    observer, frozen = (path / "panel-1/observer" for path in (root, control))
    frozen_placements, _ = assessed_placements(frozen)
    results = {}
    for rank, arms in evidence["ranks"].items():
        plan = read(observer / f"block4-canonical-rank{rank}.manifest")
        reports = []
        solo_output = None
        for case, arm, base in zip(arms, plan["arms"], frozen_placements, strict=True):
            writer, step, slot, rows = (case[key] for key in ("writer_step", "step", "slot", "rows"))
            receipt = read(observer / f"dictionary-gdn4-canonical-rank-{rank}-step-{writer:03}.json")
            if receipt != dict(rank=rank, step=writer, frozen_step=arm["step"], slot=slot, rows=rows, positions=[44, 45],
                               stock_qkv_sha256=arm["stock_qkv_sha256"], effective_sha256=plan["canonical_sha256"],
                               untouched_rows_and_z_exact=True):
                raise ValueError("canonical application failed its placement and untouched-output gates")
            _, stock_input = read_projection(observer, rank, writer, slot, rows)
            _, convolution = read_convolution(observer, rank, writer, slot)
            if sha(stock_input) != arm["input_sha256"] or sha(convolution["input"]) != plan["canonical_sha256"]:
                raise ValueError("native convolution did not consume the authenticated canonical QKV")
            if solo_output is None:
                solo_output = convolution["output"]
            _, state = read_state(observer, rank, step, slot)
            recurrent_write = read(observer / f"dictionary-gdn4-writer-rank-{rank}-step-{writer:03}.json")
            if recurrent_write["written"][1]["full"] != sha(state):
                raise ValueError("canonical recurrent write differs from the subsequent read")
            report_path = f"target-verifier-rank-{rank}-step-{step:03}.json"
            raw = read(observer / report_path)
            original = read(frozen / f"target-verifier-rank-{rank}-step-{base[0]:03}.json")
            reports.append(dict(
                **case,
                convolution_output_exact_by_token=[sha(a) == sha(b) for a, b in zip(
                    convolution["output"], solo_output, strict=True)],
                canonical_qkv_exact=True,
                token45_write_matches_next_read=True,
                raw_logits_changed_from_frozen=raw["hashes"]["target_logits"] != original["hashes"]["target_logits"],
                accepted_wire_changed_from_frozen=raw["accepted_wire_hmac"] != original["accepted_wire_hmac"],
            ))
        results[rank] = reports
    return dict(ranks=results, observer_off_positions_exact=evidence["observer_off_positions_exact"],
                restored_stream=evidence["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

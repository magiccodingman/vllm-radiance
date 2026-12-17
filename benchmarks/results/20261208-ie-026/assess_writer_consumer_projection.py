"""Grade a certified projection on the corrected writer's native consumer trajectory."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_block4_canonical import grade_gdn_frontier
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_writer_gdn5_apply import grade


def assess(root, state_control, writer_control, checkpoint, *, qsa7_writer=False, layer6_plan=None, layer6_state_control=None):
    torch.set_num_threads(2)
    observer = root / "panel-1/observer"
    placements, receipt = assessed_placements(observer)
    report = grade(root, writer_control, native_consumers=True, qsa7_writer=qsa7_writer)
    ranks = {int(rank): cases for rank, cases in report["ranks"].items()}
    grade_gdn_frontier(observer, placements, checkpoint, ranks, applied=True, state_control=state_control)
    if layer6_plan is not None:
        layer6_plan.mkdir(mode=0o700)
        grade_gdn_frontier(observer, placements, checkpoint, ranks, plan_dir=layer6_plan, layer=6)
    if layer6_state_control is not None:
        grade_gdn_frontier(observer, placements, checkpoint, ranks, applied=True,
                           state_control=layer6_state_control, layer=6)
    report["sealed_placements"] = receipt
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("state_control", type=Path)
    parser.add_argument("writer_control", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--qsa7-writer", action="store_true")
    parser.add_argument("--layer6-plan", type=Path)
    parser.add_argument("--layer6-state-control", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.state_control, args.writer_control,
                            args.checkpoint, qsa7_writer=args.qsa7_writer, layer6_plan=args.layer6_plan,
                            layer6_state_control=args.layer6_state_control), indent=2))

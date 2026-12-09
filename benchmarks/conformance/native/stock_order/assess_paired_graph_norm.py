"""Grade the controlled natural graph A/B and expose schedule differences."""
import argparse
import json
from pathlib import Path

from assess_graph_norm_dispatch import read_rows
from assess_natural_panel import difference
from check_qwen4_mtp_parity import load


def receipts(root):
    raw = read_rows(root / "width3.jsonl")
    owners = {row["response"]["id"].removeprefix("cmpl-"): (row["case"], row["trial"])
              for row in raw}
    outputs = load(root / "width3.jsonl")
    if len(owners) != len(outputs) or set(owners.values()) != set(outputs):
        raise ValueError("ambiguous API response ownership")
    timelines = []
    for rank in (0, 1):
        frames = read_rows(root / "captures" / f"ie023-natural-rank{rank}.jsonl")
        timelines.append([
            dict(mode=row["graph_mode"], batch=row["batch"], selected=row["selected"],
                 rows=[(owners[owner], index, position, lo, hi)
                       for owner, index, position, lo, hi in row["rows"]])
            for row in frames
        ])
    if timelines[0] != timelines[1]:
        raise ValueError("native graph schedule differed across ranks")
    schedule = {key: [frame for frame in timelines[0] if any(row[0] == key for row in frame["rows"])]
                for key in outputs}
    if any(not frames for frames in schedule.values()):
        raise ValueError("missing owned graph schedule for a natural request")
    return outputs, schedule


def assess(stock_root, candidate_root, target_root=None):
    stock, stock_schedule = receipts(stock_root)
    fixed, fixed_schedule = receipts(candidate_root)
    if stock.keys() != fixed.keys():
        raise ValueError("natural graph trials do not match")
    target = load(target_root / "target.jsonl") if target_root is not None else None
    if target is not None and target.keys() != stock.keys():
        raise ValueError("natural target cohort does not match the verifier trials")
    report = []
    for case, trial in stock:
        key = case, trial
        left, right = stock_schedule[key], fixed_schedule[key]
        prefix = next((index for index, (a, b) in enumerate(zip(left, right)) if a != b),
                      min(len(left), len(right)))
        delta = difference(stock[key], fixed[key])
        offset = delta["first_output_token_index"]
        # The first generated token uses the final prompt input position.
        predecessor = len(stock[key]["prompt_token_ids"]) + offset - 1 if offset is not None else None
        common_positions = [row[2] for frame in left[:prefix] for row in frame["rows"] if row[0] == key]
        receipt = dict(case=case, trial=trial, schedule_exact=left == right,
                           common_schedule_prefix_frames=prefix,
                           stock_frames=len(left), candidate_frames=len(right),
                           first_output_predecessor_in_common_schedule=(
                               predecessor in common_positions if predecessor is not None else None
                           ),
                           output=delta)
        if target is not None:
            receipt["against_target"] = dict(
                stock=difference(target[key], stock[key]), fixed=difference(target[key], fixed[key])
            )
        report.append(receipt)
    return report



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.stock, args.candidate, args.target), indent=2))

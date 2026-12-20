"""Require the requested physical FULL window before comparing focal raw logits."""
import argparse
import json
from pathlib import Path

from assess_expanded_window import data
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


def assess(root, position, *, include_fingerprints=False):
    arms = read_rows(root / "held-width3.json")
    if [row["label"] for row in arms] != ["baseline", "swap", "later-peer"]:
        raise ValueError("missing baseline, swap, or changed peer receipt")
    streams = data(root)
    capture = root / "captures"
    frames = read_rows(capture / "ie023-natural-rank0.jsonl")
    if frames != read_rows(capture / "ie023-natural-rank1.jsonl"):
        raise ValueError("FULL graph ownership differs across ranks")
    baseline = None
    baseline_history = None
    report = []
    for arm in arms:
        owners = {}
        expected = []
        for receipt in arm["outputs"]:
            salt = receipt["owner"]
            owner = "ie004-" + salt
            history_data = private_json(root / "history" / f"{salt}.json")
            authenticate(history_data)
            history = ForcedHistory(tuple(history_data["prefix"]), tuple(history_data["suffix"]))
            start = receipt["window_start"]
            if (not receipt["exact"] or receipt["history_sha256"] != history.sha256
                    or start != len(history.prefix) or receipt["committed"] != 5
                    or receipt["cached"] != 10880):
                raise ValueError("sealed window replay did not preserve custody")
            owners[receipt["case"]] = (owner, history)
            expected.extend((owner, len(expected), pos) for pos in range(start, start + 4))
        observed = [frame for frame in frames if frame["graph_mode"] == "FULL"
                    and frame["batch"] == 8 and frame["selected"] == 8
                    and [tuple(row[:3]) for row in frame["rows"]] == expected]
        if len(observed) != 1:
            raise ValueError(f"{arm['label']}: missing unique requested M8 FULL native window")
        owner, history = owners["timestamp"]
        if position != len(history.prefix) + 1:
            raise ValueError("focal position must be verifier offset one")
        focal = tuple(
            next(row for row in native_logit_observations(
                [event for event in stream if exact_native_id(event["request"], owner)], history, 5)
                 if row.position == position)
            for stream in streams
        )
        if baseline is None:
            baseline, baseline_history = focal, history.sha256
        if history.sha256 != baseline_history:
            raise ValueError("Timestamp history changed between arms")
        cases = {owner: case for case, (owner, _) in owners.items()}
        row_report = dict(label=arm["label"], rows=[(cases[owner], row, pos)
                                                   for owner, row, pos in expected],
                          timestamp_equal_to_baseline=[a == b for a, b in zip(focal, baseline, strict=True)])
        if include_fingerprints:
            row_report["timestamp_fingerprints"] = [row.value_sha256 for row in focal]
        report.append(row_report)
    return dict(position=position, graph_mode="FULL", physical_rows=8, device_cached_tokens=10880, arms=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--position", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.position), indent=2))

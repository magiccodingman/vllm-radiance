"""Summarize a completed physical resident session with graded panel receipts."""

import argparse
import json
from pathlib import Path


def summarize(root, matches):
    if (root / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("resident session failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    time = {
        name: float(value)
        for value, name in (line.split() for line in (root / "session-timing.tsv").read_text().splitlines())
    }
    records = [
        json.loads(line) for line in (root / "panel-timing.jsonl").read_text().splitlines()
    ]
    stages = ("transition", "off-before", "on", "off-after", "drain")
    sequence = [
        (number, stage)
        for number in range(1, len(matches) + 1) for stage in stages
    ]
    if [(row["panel"], row["stage"]) for row in records] != sequence:
        raise ValueError("resident panel stage sequence is incomplete or reordered")
    if any(not row["completed"] or row["start_ns"] >= row["end_ns"] for row in records):
        raise ValueError("resident session contains an incomplete stage")
    for number, match in enumerate(matches, start=1):
        if match["panel"] != f"panel-{number}" or not match["frozen_wires_exact"]:
            raise ValueError("resident session lacks exact frozen wire receipts")
    count = len(matches)
    stages_with_duration = [
        {**row, "elapsed_s": (row["end_ns"] - row["start_ns"]) / 1e9} for row in records
    ]
    bracket = sum(row["elapsed_s"] for row in stages_with_duration if row["stage"] != "transition")
    start = time["old_stop_begin"]
    total = time["restore_end"] - start
    host = [line.split() for line in (root / "host-watch.tsv").read_text().splitlines()]
    return {
        "run": root.name,
        "whole_session_s": round(total, 2),
        "amortized_wall_s": round(total / count, 2),
        "amortized_lifecycle_excluding_brackets_s": round((total - bracket) / count, 2),
        "qualified_brackets_per_session_hour": round(count * 3600 / total, 2),
        "stage_offsets_s": {key: round(value - start, 2) for key, value in time.items()},
        "panel_stages": stages_with_duration,
        "matched_evidence": matches,
        "available_host_memory_min_kib": min(int(row[1]) for row in host),
        "memory_psi_full_avg10_max": max(float(row[2]) for row in host),
        "restored_inference_stream": stream,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matches", nargs="+", type=Path)
    args = parser.parse_args()
    matches = [json.loads(path.read_text()) for path in args.matches]
    print(json.dumps(summarize(args.root, matches), indent=2))


if __name__ == "__main__":
    main()

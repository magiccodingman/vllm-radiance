#!/usr/bin/env python3
"""Compare fixed 2K/C1 crossover arms with the original A/B receipts."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

ARMS = ("a1", "b1", "b2", "a2")
COUNTERS = (
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_verified_tokens_total",
    "num_preemptions_total",
    "prompt_tokens_cached_total",
)


def load_wave(path):
    blob = path.read_bytes()
    wave = json.loads(blob)
    req, = wave["requests"]
    if (wave["input_tokens"], wave["output_tokens"], wave["submitted"], wave["completed"]) != (2048, 128, 1, 1):
        raise ValueError(f"unexpected workload or incomplete request: {path.name}")
    if wave["sampling_errors"] or wave["server_metric_error"]:
        raise ValueError(f"invalid sample telemetry: {path.name}")
    counts = {}
    for name in COUNTERS:
        values = [v for k, v in wave["server_metric_deltas"].items() if k.split("{", 1)[0] == name]
        if len(values) != 1:
            raise ValueError(f"missing or ambiguous counter {name}: {path.name}")
        counts[name] = values[0]
    for name in ("num_preemptions_total", "prompt_tokens_cached_total"):
        if counts[name]:
            raise ValueError(f"unexpected {name}: {path.name}")
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "prompt_ids": req["prompt_ids_sha256"],
        "output_ids": req["output_ids_sha256"],
        "decode_tps": wave["median_request_decode_tps"],
        "aggregate_tps": wave["aggregate_output_tps"],
        "ttft_s": wave["median_ttft_s"],
        "wall_s": wave["elapsed_s"],
        "counters": counts,
    }


def compare(run, archive_a, archive_b):
    archives = {"a": archive_a, "b": archive_b}
    arms = {}
    for arm in ARMS:
        rows = []
        for repeat in (1, 2):
            name = f"2048-c1-r{repeat}.json"
            path = run / arm / name
            if not path.is_file():
                continue
            row = load_wave(path)
            ref = load_wave(archives[arm[0]] / name)
            fields = ("prompt_ids", "output_ids", "counters")
            row["archive_match"] = {field: row[field] == ref[field] for field in fields}
            row["archive_sha256"] = ref["sha256"]
            row["archive_decode_tps"] = ref["decode_tps"]
            rows.append(row)
        arms[arm] = rows
    complete = all(len(rows) == 2 for rows in arms.values())
    matched = complete and all(all(row["archive_match"].values())
                               for rows in arms.values() for row in rows)
    report = {"run": run.name, "complete": complete, "all_archives_matched": matched,
              "arms": arms}
    if matched:
        report["decode_tps_medians"] = {
            label: median(row["decode_tps"] for arm, rows in arms.items()
                          if arm.startswith(label) for row in rows)
            for label in ("a", "b")
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive_a", type=Path)
    parser.add_argument("archive_b", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.archive_a, args.archive_b), indent=2))


if __name__ == "__main__":
    main()

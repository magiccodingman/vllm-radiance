#!/usr/bin/env python3
"""Grade repeated historical-image decode waves with physical clock receipts."""

import argparse
import hashlib
import math
import json
from pathlib import Path
from statistics import median

from assess_stock_abba import load_wave

DEVICES = {"0000:03:00.0", "0000:06:00.0"}


def counter_delta(before, after, metric, *, bucket=None):
    name = f"vllm:{metric}{{"

    def read(snapshot):
        rows = [line.rsplit(maxsplit=1)[-1] for line in snapshot.splitlines()
                if line.startswith(name) and (bucket is None or f'le="{bucket}"' in line)]
        if len(rows) != 1:
            raise ValueError(f"Missing or ambiguous {metric} bucket={bucket}")
        return float(rows[0])

    delta = read(after) - read(before)
    if not math.isfinite(delta) or delta < 0:
        raise ValueError(f"Invalid counter delta for {metric}: {delta}")
    return delta


def server_phases(directory, repeat):
    paths = [directory / f"2048-c1-r{i}.prom" for i in (repeat - 1, repeat)]
    before, after = [path.read_text() for path in paths]
    result = {}
    for phase in ("queue", "prefill", "decode"):
        metric = f"request_{phase}_time_seconds"
        if counter_delta(before, after, f"{metric}_count") != 1:
            raise ValueError(f"Expected one completed request for {metric}")
        result[f"{phase}_s"] = counter_delta(before, after, f"{metric}_sum")
    result["draft_rounds"] = counter_delta(before, after, "spec_decode_num_drafts_total")
    result["observed_intervals"] = counter_delta(before, after, "inter_token_latency_seconds_count")
    for bucket, label in (("0.025", "at_most_25ms"), ("0.05", "at_most_50ms")):
        result[label] = counter_delta(before, after, "inter_token_latency_seconds_bucket", bucket=bucket)
    result["snapshot_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return result


def assess(run, archive):
    arms = {}
    for arm in ("a1", "a2"):
        rows = []
        for repeat in (1, 2):
            name = f"2048-c1-r{repeat}.json"
            path = run / arm / name
            row = load_wave(path)
            reference = load_wave(archive / arm / name)
            fields = ("prompt_ids", "output_ids", "counters")
            row["archive_match"] = {field: row[field] == reference[field] for field in fields}
            row["archive_sha256"] = reference["sha256"]
            row["archive_counters"] = reference["counters"]
            row["archive_decode_tps"] = reference["decode_tps"]
            request, = json.loads(path.read_bytes())["requests"]
            first, last = request["decode_window_monotonic_s"]
            samples = request["decode_clock_samples"]
            if not samples or any(
                not first <= s["begin_monotonic_s"] <= s["end_monotonic_s"] <= last
                or s["hz"].keys() != DEVICES
                or any(clocks.keys() != {"sclk", "mclk"} or min(clocks.values()) < 0
                       for clocks in s["hz"].values())
                for s in samples
            ):
                raise ValueError(f"Invalid decode clock coverage: {path}")
            row["clock_sample_count"] = len(samples)
            row["median_clocks_hz"] = {
                device: {clock: median(s["hz"][device][clock] for s in samples)
                         for clock in ("sclk", "mclk")}
                for device in sorted(DEVICES)
            }
            row["server_phases"] = server_phases(path.parent, repeat)
            row["archive_server_phases"] = server_phases(archive / arm, repeat)
            rows.append(row)
        arms[arm] = rows
    return {"run": run.name, "archive": archive.name, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.archive), indent=2))


if __name__ == "__main__":
    main()

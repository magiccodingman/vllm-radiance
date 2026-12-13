#!/usr/bin/env python3
"""Grade repeated historical-image decode waves with physical clock receipts."""

import argparse
import json
from pathlib import Path
from statistics import median

from assess_stock_abba import load_wave

DEVICES = {"0000:03:00.0", "0000:06:00.0"}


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

"""Summarize the installed real-batch CUDAGraph runtime-mode log."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


ROW = re.compile(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(?:CUDAGraphMode\.)?(NONE|PIECEWISE|FULL)\s*\|\s*(\d+)\s*\|")


def assess(log, *, full_rows=(1,), required_modes=("FULL", "NONE")):
    counts = Counter()
    for match in ROW.finditer(log):
        unpadded, padded, padding, mode, count = match.groups()
        geometry = int(unpadded), int(padded), int(padding)
        if int(count) <= 0 or geometry[1] - geometry[0] != geometry[2]:
            raise ValueError("Invalid CUDAGraph telemetry geometry or count")
        counts[(mode, *geometry)] += int(count)
    if {mode for mode, *_ in counts} != set(required_modes):
        raise ValueError("Missing or unexpected real CUDAGraph runtime modes")
    observed = {a for mode, a, _, _ in counts if mode == "FULL"}
    if not observed.issubset(full_rows) or any(
            a != b or c != 0 for mode, a, b, c in counts if mode == "FULL"):
        raise ValueError("FULL replay appeared outside the authorized unpadded geometry")
    return [dict(mode=mode, unpadded=a, padded=b, padding=c, iterations=count)
            for (mode, a, b, c), count in sorted(counts.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.log.read_text()), indent=2))

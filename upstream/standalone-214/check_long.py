"""Validate completed long_agents.py captures without a tokenizer or a GPU."""

import json
import sys
from pathlib import Path


def compare(directory, baseline, replay, size):
    rows = []
    for stem in (baseline, replay):
        row = json.loads((directory / f"{stem}.json").read_text())
        if len(row["tokens"]) != size or row["usage"]["completion_tokens"] != size:
            raise ValueError(f"{stem} incomplete output")
        rows.append(row)
    a, b = rows
    if a["input_sha"] != b["input_sha"]:
        raise ValueError(f"{baseline} vs {replay} different inputs")
    for step, (x, y) in enumerate(zip(a["tokens"], b["tokens"])):
        if x != y:
            raise ValueError(f"{baseline} vs {replay} first changed token at {step}")


def check(directory, ladder=False):
    if ladder:
        for k in (8, 32, 64, 128, 256, 512, 1024):
            compare(directory, f"1-k{k}start.0", f"1-k{k}repeat.0", 128)
        return 7
    for c in (8, 4, 2, 1):
        for i in range(c):
            compare(directory, f"16-sustained.{i}", f"{c}-sustained.{i}", 3840)
    return 15


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--ladder"]):
        raise SystemExit("expected DIRECTORY [--ladder]")
    print(check(Path(sys.argv[1]), len(sys.argv) == 3), "matched replays")

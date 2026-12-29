"""Check the wider fanout, uneven tails and actual decode fan-in."""

import json
import sys
from pathlib import Path

from continuations import compare, panel


def read(directory, fan, draft):
    lines = (directory / "server.log").read_text().splitlines()
    if any(line.startswith("E ") or "finish=error" in line for line in lines):
        raise ValueError("server failure")
    proposals = [int(line.split()[2]) for line in lines if line.startswith("IVSTEP ")]
    if any(k > 0 for k in proposals) != draft:
        raise ValueError("wrong verification mode")
    batch = [int(line.split()[1]) for line in lines if line.startswith("IVSTEP ")]
    if max(batch, default=0) < 32:
        raise ValueError("no witnessed C32 decode")
    return panel(
        map(json.loads, (directory / "results").read_text().splitlines()),
        wide=not fan,
        fan=fan,
    )


def repeats(rows):
    seen = {}
    pairs = []
    for row in rows:
        key = row["i"], row["length"]
        if key in seen:
            pairs.append((seen[key], row))
        else:
            seen[key] = row
    return compare(pairs)


if __name__ == "__main__":
    fan = sys.argv[1:2] == ["--fan"]
    a, b = map(Path, sys.argv[2:] if fan else sys.argv[1:])
    if a.samefile(b):
        raise ValueError("same capture")
    target, draft = read(a, fan, False), read(b, fan, True)
    tests = dict(
        target=repeats(target),
        draft=repeats(draft),
        between=compare(zip(target, draft, strict=True)),
    )
    print(json.dumps(tests, indent=2))
    raise SystemExit(
        int(any(t["pairs"] != t["identical_top5"] for t in tests.values()))
    )

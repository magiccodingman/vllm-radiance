"""Strict fixed-topology continuation gate. Keeps comparison mode for negative controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from continuations import compare, panel, within


def check(path, heldout):
    buf = path.read_bytes()
    rows = panel(map(json.loads, buf.splitlines()))
    if rows[0]["i"] != (8 if heldout else 0):
        raise ValueError("wrong panel")
    for r in rows:
        for top in r["top"]:
            if (
                len({t for t, p in top}) != 5
                or not all(
                    type(t) is int and t >= 0 and math.isfinite(p) for t, p in top
                )
                or any(a[1] < b[1] for a, b in zip(top, top[1:]))
            ):
                raise ValueError("invalid top five")
    return rows, hashlib.sha256(buf).hexdigest()


def evaluate(target, draft, heldout):
    a, ah = check(target, heldout)
    b, bh = check(draft, heldout)
    tests = {
        **{"target_" + k: v for k, v in within(a).items()},
        **{"draft_" + k: v for k, v in within(b).items()},
        "between": compare(zip(a, b, strict=True)),
    }
    return dict(
        target_sha256=ah,
        draft_sha256=bh,
        tests=tests,
        passed=all(
            t["pairs"] == t["identical_ids"] == t["identical_top5"]
            for t in tests.values()
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("target", "draft", "heldout_target", "heldout_draft"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    paths = [p.resolve() for p in vars(a).values()]
    if len(set(paths)) != 4:
        parser.error("provide four distinct captures")
    out = dict(
        discovery=evaluate(*paths[:2], False), heldout=evaluate(*paths[2:], True)
    )
    print(json.dumps(out, indent=2))
    raise SystemExit(int(not all(p["passed"] for p in out.values())))

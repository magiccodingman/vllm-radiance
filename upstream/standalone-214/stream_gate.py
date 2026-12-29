"""Compare matched streaming panels. Allow drift only in the historical arm."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

SPECS = [(1, 21), (1, 22), (2, 21), (4, 21), (8, 21), (16, 21), (32, 21), (32, 22)]


def summarize(waves):
    seen = {}
    changed = []
    stats = []
    repeated = 0
    for wave, (count, trial) in zip(waves, SPECS, strict=True):
        rows = wave["rows"]
        if wave["spec"] != f"{count},512,128,{trial}" or len(rows) != count:
            raise ValueError("wrong wave or incomplete capture")
        if not re.fullmatch("[a-f0-9]{64}", wave["input"]):
            raise ValueError("invalid input hash")
        if (
            not math.isclose(wave["tps"] * wave["wall"], count * 128)
            or wave["wall"] <= 0
        ):
            raise ValueError("invalid throughput")
        for i, row in enumerate(rows):
            key = (trial, i)
            digest = row["digest"]
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("invalid token digest")
            repeated += key in seen
            if seen.setdefault(key, digest) != digest:
                changed.append(dict(trial=trial, thread=i, concurrency=count))
        stats.append(
            dict(
                spec=wave["spec"],
                input=wave["input"],
                tps=round(wave["tps"], 2),
                median_decode=round(statistics.median(r["decode"] for r in rows), 2),
                median_ttft_s=round(statistics.median(r["first"] for r in rows), 3),
                proposed_accepted=wave["draft"],
            )
        )
    return dict(waves=stats, repeated=repeated, changed=changed)


def compare(stock, candidate):
    a, b = map(summarize, (stock, candidate))
    for x, y in zip(a["waves"], b["waves"], strict=True):
        if x["input"] != y["input"]:
            raise ValueError("different prompt hashes")
    return dict(stock=a, candidate=b, passed=not b["changed"])


def paired(target, draft):
    """Compare every request, including rows seen only once in a C32 wave."""
    target, draft = list(target), list(draft)
    a, b = summarize(target), summarize(draft)
    if any(w["draft"] != [0, 0] for w in target):
        raise ValueError("expected target-only control")
    if not any(w["draft"][0] > 0 for w in draft):
        raise ValueError("no speculative work")
    mismatches = []
    total = 0
    for x, y in zip(target, draft, strict=True):
        if x["input"] != y["input"]:
            raise ValueError("different prompt hashes")
        for i, (left, right) in enumerate(zip(x["rows"], y["rows"], strict=True)):
            total += 1
            if left["digest"] != right["digest"]:
                mismatches.append(dict(spec=x["spec"], thread=i))
    return dict(
        target=a,
        draft=b,
        compared=total,
        mismatches=mismatches,
        passed=not (a["changed"] or b["changed"] or mismatches),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--paired",
        action="store_true",
        help="require invariant target and draft, including across modes",
    )
    parser.add_argument("captures", nargs=2, type=Path)
    args = parser.parse_args()
    a, b = args.captures
    if a.samefile(b):
        raise ValueError("identical captures")
    check = paired if args.paired else compare
    report = check(*(map(json.loads, p.read_text().splitlines()) for p in (a, b)))
    print(json.dumps(report, indent=2))
    raise SystemExit(int(not report["passed"]))

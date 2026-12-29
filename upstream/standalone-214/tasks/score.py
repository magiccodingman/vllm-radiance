"""Run python3 score.py natural.jsonl to create judgments and print summaries."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from bench import lookup_bin


def agent_ok(r):
    if not r["valid"] or len(r["turns"]) != 2:
        return False
    a, b = [t["choice"] for t in r["turns"]]
    (call,) = a["message"]["tool_calls"]
    ticket = f"WH-{32145 + 73 * r['i']}"
    return (
        a["finish_reason"] == "tool_calls"
        and call["type"] == "function"
        and call["function"]["name"] == "lookup_bin"
        and json.loads(call["function"]["arguments"]) == {"ticket": ticket}
        and b["finish_reason"] == "stop"
        and not b["message"].get("tool_calls")
        and b["message"]["content"].strip() == lookup_bin(ticket) == r["expected"]
    )


def main(path, existing):
    if not existing:
        existing = path.with_suffix(".judgments.jsonl")
        data = subprocess.check_output(
            [sys.executable, Path(__file__).with_name("check.py"), path]
        )
        with existing.open("xb") as f:
            f.write(data)
    judgments = iter(map(json.loads, existing.read_text().splitlines()))
    buckets = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "code":
            j = next(judgments)
            if j["row_sha256"] != hashlib.sha256(line.encode()).hexdigest():
                raise ValueError("unmatched code receipt")
            ok = j["status"] == "pass"
        else:
            ok = agent_ok(r)
        buckets[r["kind"], r["c"]].append((r, ok))
    if next(judgments, None) is not None:
        raise ValueError("extra code receipts")
    for (kind, c), rows in buckets.items():
        n = len(rows)
        if n % c or [r["i"] for r, _ in rows] != list(range(n)):
            raise ValueError("incomplete waves")
        wall = sum(r["wave_s"] for r, _ in rows[::c])
        times = sorted(r["seconds"] for r, _ in rows)
        tokens = sum(
            t.get("usage", {}).get("completion_tokens", 0)
            for r, _ in rows
            for t in r["turns"]
        )
        passed = sum(ok for _, ok in rows)
        print(
            json.dumps(
                {
                    "kind": kind,
                    "c": c,
                    "n": n,
                    "passed": passed,
                    "seconds": wall,
                    "p50_s": times[math.ceil(0.5 * n) - 1],
                    "p95_s": times[math.ceil(0.95 * n) - 1],
                    "output_tokens": tokens,
                    "tps": tokens / wall,
                    "passed_per_s": passed / wall,
                }
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--existing", type=Path)
    args = p.parse_args()
    main(args.path, args.existing)

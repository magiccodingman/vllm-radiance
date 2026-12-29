"""Summarize completed turns, including mismatches, without importing model dependencies."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def validate_pair(reference, candidate, turns, count):
    """Recheck raw captures independently. Control arms do not count as a repeat."""
    failed = []
    for t in range(turns + 1):
        n = 156 if t else 32
        outputs = []
        for arm in (reference, candidate):
            summary = json.loads((arm / f"turn{t}.json").read_text())
            if summary["stats"]["turn"] != t or len(summary["rows"]) != count:
                raise ValueError("invalid turn")
            current = []
            for i, summary_row in enumerate(summary["rows"]):
                r = json.loads((arm / f"{count}-turn{t}.{i}.json").read_text())
                u = r["usage"]
                y = r["tokens"]
                if (
                    summary_row["i"] != i
                    or len(y) != n
                    or len(r["arrivals"]) != n
                    or r["finish"] != "length"
                    or u["prompt_tokens"] != summary_row["prompt"]
                    or u["completion_tokens"] != n
                    or u["prompt_tokens_details"]["cached_tokens"]
                    != summary_row["cached"]
                    or hashlib.sha256(json.dumps(y).encode()).hexdigest()
                    != summary_row["output"]
                ):
                    raise ValueError("invalid capture")
                current.append((r["input_sha"], y))
            outputs.append(current)
        for i, ((a, x), (b, y)) in enumerate(zip(*outputs, strict=True)):
            if a != b:
                raise ValueError(f"prompt mismatch {t}/{i}")
            if x != y:
                failed.append(
                    [
                        t,
                        i,
                        next(
                            j
                            for j, (v, w) in enumerate(zip(x, y, strict=True))
                            if v != w
                        ),
                    ]
                )
    return failed


def summarize(path, turns, count):
    reports = [
        json.loads((path / f"turn{i}.json").read_text()) for i in range(turns + 1)
    ]
    result = {}
    for name, group in [("cold", reports[:1]), ("warm", reports[1:])]:
        rows = []
        elapsed = 0
        for panel in group:
            s = panel["stats"]
            if len(panel["rows"]) != count or sorted(
                r["i"] for r in panel["rows"]
            ) != list(range(count)):
                raise ValueError("incomplete panel")
            elapsed += s["elapsed"]
            rows.extend(panel["rows"])
        if (
            not rows
            or elapsed <= 0
            or any(
                not 0 <= r["cached"] <= r["prompt"]
                or r["prompt"] - r["cached"] != r["prefill"]
                for r in rows
            )
        ):
            raise ValueError("invalid counts")

        def p95(key, rows=rows):
            return sorted(r[key] for r in rows)[math.ceil(0.95 * len(rows)) - 1]

        result[name] = {
            "calls": len(rows),
            "seconds": elapsed,
            "turns_min": 60 * len(rows) / elapsed,
            "tps": len(rows) * (32 if name == "cold" else 156) / elapsed,
            "ttft50": statistics.median(r["ttft"] for r in rows),
            "ttft95": p95("ttft"),
            "duration95": p95("duration"),
            "max_gap95": p95("gap"),
            "prompt": sum(r["prompt"] for r in rows),
            "prefill": sum(r["prefill"] for r in rows),
            "zero_hit": sum(r["cached"] == 0 for r in rows),
            "mismatch": sum(not r["match"] for r in rows),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("turns", type=int)
    parser.add_argument("arms", type=Path, nargs="+")
    args = parser.parse_args()
    results = {}
    for arm in args.arms:
        receipt = summarize(arm, args.turns, args.count)
        if arm != args.arms[0]:
            receipt["first_forks"] = validate_pair(
                args.arms[0], arm, args.turns, args.count
            )
        results[str(arm)] = receipt
    print(json.dumps(results, indent=2))
    if any(x.get("first_forks") for x in results.values()):
        raise SystemExit("greedy output changed")

"""Join objective answer checks to installed rank-local dispatch receipts."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from assess_qwen4_full_graph_telemetry import assess as graph_telemetry
from assess_qwen4_packaged_natural import REQUEST, SITES
from check_qwen4_packaged_answer_holdouts import TASKS


def assess(root, eager_reference=None, *, tp_size=2, require_full=False, target_only_reference=None):
    rows = json.loads((root / "answer-holdouts.json").read_text())
    expected = [(name, arm) for name in TASKS for arm in ("stock", "cert", "cert", "stock")]
    if [(row["task"], row["arm"]) for row in rows] != expected:
        raise ValueError("Paired answer panel is incomplete or reordered")
    requests = {row["tag"]: row for row in rows}
    if list(requests) != list(range(700, 700 + len(expected))):
        raise ValueError("Duplicate or missing marked request")
    evidence = {}
    files = {path.name for path in (root / "capture").glob("rank*.jsonl")}
    if files != {f"rank{rank}.jsonl" for rank in range(tp_size)}:
        raise ValueError("Answer panel rank receipts do not match TP profile")
    for rank in range(tp_size):
        seen = set()
        for line in (root / "capture" / f"rank{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            match = REQUEST.fullmatch(row["request"])
            if match is None:
                raise ValueError("Unexpected installed request marker")
            arm, tag = match.groups()
            tag = int(tag)
            answer = requests[tag]
            key = tag, row["site"]
            if (row["rank"] != rank or row["mode"] != arm or arm != answer["arm"]
                    or row["graph_mode"] != "NONE" or row["rows"] != answer["prompt_tokens"]
                    or row["site"] not in SITES or key in seen):
                raise ValueError("Rank-local projection evidence did not bind the paired geometry")
            if arm == "cert" and (not math.isfinite(row["certified_ms"]) or row["certified_ms"] <= 0):
                raise ValueError("Certified projection lacked an observed execution duration")
            if tp_size == 1 and arm == "cert":
                width = {"main_qkv": 4608, "gdn_qkvz": 6144}[row["site"]]
                if row.get("tp_size") != 1 or row.get("tile_widths") != [width, width]:
                    raise ValueError("TP1 answer panel did not attest both certified output tiles")
            seen.add(key)
        if seen != {(tag, site) for tag in requests for site in SITES}:
            raise ValueError("Missing installed projection receipts")
        evidence[rank] = len(seen)
    results = {}
    for task in TASKS:
        selected = [row for row in rows if row["task"] == task]
        if len({row["prompt_tokens"] for row in selected}) != 1:
            raise ValueError("Prompt geometry varied across paired controls")
        cases = {}
        for arm in ("stock", "cert"):
            pair = [row for row in selected if row["arm"] == arm]
            cases[arm] = dict(exact_answers=sum(row["exact_answer"] for row in pair),
                              repeat_wire_exact=pair[0]["wire_sha256"] == pair[1]["wire_sha256"],
                              median_wall_ms=statistics.median(row["wall_ms"] for row in pair))
        results[task] = cases
    result = dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                  guarded_events=evidence, results=results, requests=rows)
    if require_full or eager_reference is not None:
        result["runtime"] = graph_telemetry((root / "full-replay-window.log").read_text())
    if require_full:
        expected = Counter(row["prompt_tokens"] for row in rows)
        actual = {row["unpadded"]: row["iterations"] for row in result["runtime"]
                  if row["mode"] == "NONE" and row["unpadded"] == row["padded"] and row["padding"] == 0}
        if actual != expected:
            raise ValueError("Native prefill telemetry did not match the complete answer panel")
    if eager_reference is not None:
        reference = json.loads(eager_reference.read_text())["requests"]
        fields = ("task", "arm", "tag", "prompt_tokens")
        if [[row[k] for k in fields] for row in reference] != [[row[k] for k in fields] for row in rows]:
            raise ValueError("Eager and FULL prompt geometry or request order changed")
        result["cross_mode"] = [
            dict(tag=candidate["tag"], wire_exact=old["wire_sha256"] == candidate["wire_sha256"],
                 answer_exactness_equal=old["exact_answer"] == candidate["exact_answer"])
            for old, candidate in zip(reference, rows, strict=True)
        ]
    if target_only_reference is not None:
        reference = json.loads(target_only_reference.read_text())["requests"]
        identity = ("task", "arm", "tag", "prompt_tokens")
        totals = {arm: Counter() for arm in ("stock", "cert")}
        comparisons = []
        for baseline, candidate in zip(reference, rows, strict=True):
            if any(baseline[field] != candidate[field] for field in identity):
                raise ValueError("Target-only and speculative answer geometry changed")
            counts = candidate["speculative"]
            if (set(counts) != {"drafts", "drafted", "accepted"}
                    or any(not math.isfinite(value) or value < 0 or int(value) != value
                           for value in counts.values())
                    or not counts["drafted"] >= max(counts["accepted"], counts["drafts"])
                    or bool(counts["drafted"]) != bool(counts["drafts"])):
                raise ValueError("Invalid request-local speculation counters")
            totals[candidate["arm"]].update(counts)
            comparisons.append(dict(tag=candidate["tag"],
                                    wire_exact=baseline["wire_sha256"] == candidate["wire_sha256"],
                                    target_only_correct=baseline["exact_answer"],
                                    speculative_correct=candidate["exact_answer"]))
        if any(not total["accepted"] > 0 for total in totals.values()):
            raise ValueError("Both arms must exercise successful speculative acceptance")
        result["speculative_totals"] = totals
        result["target_only_comparison"] = comparisons
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--eager-reference", type=Path)
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--target-only-reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.eager_reference, tp_size=args.tp_size,
                            require_full=args.require_full,
                            target_only_reference=args.target_only_reference), indent=2, allow_nan=False))

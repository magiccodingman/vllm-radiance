"""Summarize a finished run. Emit metrics, no benchmark text, credentials or token histories."""

import itertools
import json
import sys
from pathlib import Path
from statistics import mean, median

root = Path(sys.argv[1])


def records(tag, suffix):
    path = root / f"{tag}-{suffix}.jsonl"
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


def percentile(nums, p):
    s = sorted(nums)
    t = (len(s) - 1) * p
    i = int(t)
    return s[i] + (t - i) * (s[min(i + 1, len(s) - 1)] - s[i])


def kl_stats(r):
    k = [i["kl"] for i in r]
    return {
        "n": len(k),
        "mean": mean(k),
        "p95": percentile(k, 0.95),
        "p99": percentile(k, 0.99),
        "max": max(k),
        "top1": sum(i["match"] for i in r),
    }


kl = json.loads((root / "kl.json").read_text())
out = {k: v for k, v in kl.items() if k != "rows"}
out["KL"] = {}
tags = ["bf", "int8", "gb", "gi2"]
for a, b in itertools.permutations(tags, 2):
    rows = [r for r in kl["rows"] if r["ref"] == a + "kl" and r["test"] == b + "kl"]
    out["KL"][a + "->" + b] = {"all": kl_stats(rows)}
    for doc in kl["docs"]:
        out["KL"][a + "->" + b][doc["source"]] = kl_stats(
            [r for r in rows if r["source"] == doc["source"]]
        )
ids = {}


def same(key, sha):
    assert ids.setdefault(key, sha) == sha, key


for tag in tags:
    arm = out[tag] = {}
    for suffix in ("", "replay"):
        for r in records(tag + suffix, "ladder"):
            key = f"{r['seed']}.{r['length']}.{r['task']}"
            same(key, r["promptHash"])
            arm.setdefault("ladder" + suffix, {})[key] = {
                k: r[k] for k in ["exact", "values", "wall", "timings", "promptHash"]
            }
    arm["mr"] = {}
    for r in records(tag, "mr"):
        same("mr" + r["key"], r["usage"]["prompt_tokens"])
        arm["mr"][r["key"]] = {
            k: r[k]
            for k in (
                "score",
                "ratio",
                "prefix",
                "finish",
                "seconds",
                "usage",
                "timings",
                "same_alphanumeric",
                "same_numbers",
                "same_whitespace_normalized",
            )
            if k in r
        }
    arm["ruler"] = {}
    for r in records(tag, "ruler"):
        same(r["case"], r["promptHash"])
        arm["ruler"][r["case"]] = {
            k: r[k] for k in ["recall", "prompt", "wall", "promptHash"]
        }
    arm["aa"] = {}
    for r in records(tag, "aa"):
        same("aa" + str(r["qid"]), r["promptHash"])
        arm["aa"][r["qid"]] = {
            k: r[k] for k in ["finish", "wall", "timings", "promptHash"]
        }
    target = {}
    for mode in ("target", "df"):
        for r in records(tag + mode, "perf"):
            key = f"{r['c']}.{r['trial']}"
            seq = [x["ids"] for x in r["results"]]
            t = [x["stats"] for x in r["results"]]
            tokens = sum(map(len, seq))
            assert tokens == 192 * r["c"]
            if mode == "target":
                target[key] = seq
            prev = target[key]
            changes = [
                next(
                    (k for k, (x, y) in enumerate(zip(i, j, strict=True)) if x != y),
                    None,
                )
                for i, j in zip(seq, prev, strict=True)
            ]
            arm.setdefault(mode, {})[key] = {
                "wall": r["wall"],
                "tokens": tokens,
                "tps": tokens / r["wall"],
                "ttft_ms": median(x["ttft_ms"] for x in t),
                "draft": sum(x.get("draft_n", 0) for x in t),
                "accepted": sum(x.get("draft_n_accepted", 0) for x in t),
                "first_change": changes,
            }

    for r in records(tag, "follow"):
        same(r["case"], r["promptHash"])
        if r["variant"] == "new":
            arm["aa"][r["qid"]] = {
                k: r[k] for k in ["finish", "wall", "timings", "promptHash"]
            }
        else:
            if r["variant"] in ["cold", "warm", "repeat"]:
                assert r["promptHash"] == arm["aa"][44]["promptHash"]
                assert r["usage"]["prompt_tokens"] == 83168
            arm.setdefault("repeats", {})[r["variant"]] = {
                k: r[k] for k in ["meta", "timings", "promptHash", "answer", "finish"]
            }
    # Bind manual grades to the original prompt and answer. Changed runs need new grading.
    import hashlib

    grades = json.loads(Path(__file__).with_name("adjudication.json").read_text())[tag]
    for r in records(tag, "aa") + records(tag, "follow"):
        if r.get("variant", "new") != "new":
            continue
        grade = grades[str(r["qid"])]
        digest = hashlib.sha256((r["promptHash"] + r["answer"]).encode()).hexdigest()
        arm["aa"][r["qid"]]["pass"] = (
            grade["pass_value"] if grade["digest"] == digest else None
        )
    for qid, x in arm["aa"].items():
        x["input"] = x["timings"]["cache_n"] + x["timings"]["prompt_n"]
        same("length-" + str(qid), x["input"])
    bb = root / (tag + "df-bb")
    if bb.exists():
        b = json.loads(bb.read_text())
        stats = {}
        weights = b["config"]["weights"]
        for name, samples in b["single_stream"].items():
            assert all(r["ok"] for r in samples)
            stats[name] = {
                col: median(r[col] for r in samples)
                for col in ["ttft_ms", "decode_tps", "completion_tokens"]
            }
            stats[name]["n"] = len(samples)
        arm["bb"] = {
            "medians": stats,
            "weights": weights,
            "weighted": sum(
                stats[name]["decode_tps"] * w for name, w in weights.items()
            )
            / sum(weights.values()),
        }
    arm["vision"] = [
        {
            key: r[key]
            for key in ("label", "text", "usage", "finish", "vram", "seconds")
            if key in r
        }
        for r in records(tag + "vis", "vision")
    ]
    arm["probes"] = records(tag, "probe")
for mode in ("target", "df"):
    old = records("orig" + mode, "perf")
    new = records("int8" + mode, "perf")
    if old and new:
        checks = []
        for a, b in zip(old, new, strict=True):
            assert (a["c"], a["trial"]) == (b["c"], b["trial"])
            checks.append(
                {
                    "c": a["c"],
                    "trial": a["trial"],
                    "old_wall": a["wall"],
                    "new_wall": b["wall"],
                    "first_change": [
                        next(
                            (
                                k
                                for k, (v, w) in enumerate(
                                    zip(x["ids"], y["ids"], strict=True)
                                )
                                if v != w
                            ),
                            None,
                        )
                        for x, y in zip(a["results"], b["results"], strict=True)
                    ],
                }
            )
        out["regression_" + mode] = checks
print(json.dumps(out, indent=2))

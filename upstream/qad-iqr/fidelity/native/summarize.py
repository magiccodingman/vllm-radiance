"""Audit paired streaming results. Publish numbers and fingerprints without responses."""

import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from statistics import median

WAVES = {
    "shared1": 1,
    "shared4": 4,
    "shared16": 16,
    "shared32": 32,
    "unique4": 4,
    "unique32": 32,
    "long1": 1,
    "closing1": 1,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def memory(root, tp):
    rows = [list(map(int, s.split())) for s in (root / "vram").read_text().splitlines()]
    if not rows or any(len(r) != 2 for r in rows):
        raise ValueError(root)
    peaks = [max(col) for col in zip(*rows, strict=True)]
    host = list(
        map(int, re.findall(r"VmHWM:\s+(\d+)", (root / "host-kib").read_text()))
    )
    if not host:
        raise ValueError(root)
    return {
        "device_peak_bytes": peaks[-tp:],
        "host_process_peak_kib": max(host),
        "samples": len(rows),
    }


def engine(path):
    def snapshot(moment):
        text = path.with_suffix(f".{moment}.metrics").read_text()
        fields = {}
        for name, value in re.findall(
            r"^radiance:(\w+)(?:\{.*?\})?\s+([0-9.eE+-]+)$", text, re.MULTILINE
        ):
            if name.startswith(
                (
                    "engine_steps_",
                    "engine_step_seconds",
                    "lookup_",
                    "suffix_",
                    "kv_cache_max_",
                    "draft_accepted_total",
                    "draft_hybrid_",
                    "attn_cached_",
                    "prefill_tokens_total",
                    "decode_tokens_total",
                )
            ) and (name.endswith("_total") or name.startswith("kv_cache_max_")):
                if name in fields:
                    raise ValueError(name)
                fields[name] = float(value)
        first = re.findall(
            r'^radiance:draft_position_reached_total\{[^}]*position="0"[^}]*\}\s+([0-9.eE+-]+)$',
            text,
            re.MULTILINE,
        )
        if len(first) > 1:
            raise ValueError("multiple first-position counters")
        fields["verify_rows"] = float(first[0]) if first else 0
        return fields

    a, b = snapshot("before"), snapshot("after")
    d = {k: v if k.startswith("kv_cache_max_") else v - a[k] for k, v in b.items()}
    steps = d["engine_steps_decode_total"] + d["engine_steps_mixed_total"]
    prefill = d["engine_step_seconds_total"] - d["engine_step_seconds_decode_total"]
    return {
        "kv_tokens": d["kv_cache_max_tokens"],
        "kv_bytes": d["kv_cache_max_bytes"],
        "hybrid_lookup": d.get("draft_hybrid_lookup_total"),
        "hybrid_head": d.get("draft_hybrid_head_total"),
        "verified_rows": d["verify_rows"],
        "accepted_per_verified_row": d["draft_accepted_total"] / d["verify_rows"]
        if d["verify_rows"]
        else None,
        "lookup_proposals": d["lookup_proposals_total"],
        "suffix_accepted": d["suffix_accepted_total"],
        "decode_and_mixed_steps": steps,
        "accepted_per_decode_or_mixed_step": d["draft_accepted_total"] / steps
        if steps
        else None,
        "prefill_per_non_decode_second": d["prefill_tokens_total"] / prefill
        if prefill > 0
        else None,
    }


def measure(path, n):
    data = path.read_bytes()
    r = json.loads(data)
    rows = r["rows"]
    if len(rows) != n or any(x["usage"]["completion_tokens"] != 128 for x in rows):
        raise ValueError(path)
    if not math.isclose(r["aggregate"], n * 128 / r["wall"]):
        raise ValueError(path)
    counts = r["counts"]
    accepted = counts["draft_accepted"]
    proposed = counts["draft_tokens"]
    if not 0 <= accepted <= proposed:
        raise ValueError(path)
    return {
        "sha256": sha(data),
        "engine": engine(path),
        "input": sha(json.dumps([x["prompt_sha"] for x in rows]).encode()),
        "prompt": r["prompt_tokens"],
        "tps": r["aggregate"],
        "ttft_ms": r["ttft_ms"],
        "tpot_ms": r["tpot_ms"],
        "decode_tps": median(x["after_first_text_tps"] for x in rows),
        "counts": counts,
        "acceptance": accepted / proposed if proposed else None,
    }


def summarize(root, prefix, reps, layouts=(1, 2)):
    result = {}
    for tp in layouts:
        for width in (0, 15):
            trials = []
            for rep in range(1, reps + 1):
                pair = {}
                for variant in ("base", "trial"):
                    path = root / f"{prefix}-{variant}-{tp}-{width}-timing-{rep}"
                    if not (path / "server.log").stat().st_size:
                        raise ValueError(path)
                    pair[variant] = {
                        "profile": sha((path / "profile.yaml").read_bytes()),
                        "memory": memory(path, tp),
                        "waves": {
                            k: measure(path / f"{k}.json", n) for k, n in WAVES.items()
                        },
                    }
                if pair["base"]["profile"] != pair["trial"]["profile"]:
                    raise ValueError("profile mismatch")
                for wave in WAVES:
                    a, b = [pair[v]["waves"][wave] for v in ("base", "trial")]
                    if (a["input"], a["prompt"]) != (b["input"], b["prompt"]):
                        raise ValueError("prompt mismatch")
                    if width == 0 and (
                        a["counts"]["draft_tokens"] or b["counts"]["draft_tokens"]
                    ):
                        raise ValueError("target proposed")
                trials.append(pair)
            table = {}
            for wave in WAVES:
                a, b = [
                    [x[v]["waves"][wave]["tps"] for x in trials]
                    for v in ("base", "trial")
                ]
                gains = [100 * (y / x - 1) for x, y in zip(a, b, strict=True)]
                table[wave] = {
                    "control": median(a),
                    "candidate": median(b),
                    "paired_pct": median(gains),
                    "range_pct": [min(gains), max(gains)],
                    "stdev_pct": statistics.stdev(gains) if reps > 1 else None,
                }
            result[f"tp{tp}-draft{width}"] = {"summary": table, "trials": trials}
    return result


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            summarize(Path("reports"), sys.argv[1], int(sys.argv[2])),
            indent=2,
            allow_nan=False,
        )
    )

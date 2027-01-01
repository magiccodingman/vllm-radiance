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
        "input": sha(json.dumps([x["prompt_sha"] for x in rows]).encode()),
        "prompt": r["prompt_tokens"],
        "tps": r["aggregate"],
        "ttft_ms": r["ttft_ms"],
        "tpot_ms": r["tpot_ms"],
        "decode_tps": median(x["after_first_text_tps"] for x in rows),
        "counts": counts,
        "acceptance": accepted / proposed if proposed else None,
    }


def summarize(root, prefix, reps):
    result = {}
    for tp in (1, 2):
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

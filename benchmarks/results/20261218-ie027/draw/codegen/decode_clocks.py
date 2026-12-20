"""Select only telemetry samples inside the decode window of single requests."""
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


def report(d):
    root = d / "receipts"
    t0 = json.loads((root / "run.start.json").read_text())["record"]["utc_ns"]
    windows = []
    for path in sorted(root.glob("request-*.json"))[:96]:
        r = json.loads(path.read_text())["record"]
        start = (t0+r["offset_ns"])/1e9
        windows.append((start+r["ttft_ms"]/1000, start+r["elapsed_ns"]/1e9))
    cards = {}
    for line in (d / "telemetry.jsonl").read_text().splitlines():
        raw = json.loads(line)
        if not any(a < raw["epoch_seconds"] < b for a,b in windows):
            continue
        for gpu in raw["gpus"]:
            if gpu["device"] in ("card0", "card1"):
                cards.setdefault(gpu["device"], []).append(gpu)
    result = {}
    for name, rows in cards.items():
        stats = result[name] = dict(n=len(rows), link=Counter(r["pcie clock level"] for r in rows))
        for key in ("sclk clock speed:", "mclk clock speed:", "fclk clock speed:",
                    "GPU use (%)", "Average Graphics Package Power (W)"):
            vals = [float(m.group()) for r in rows if (m:=re.search(r"[0-9.]+",str(r[key])))]
            if vals:
                stats[key] = statistics.median(vals)
    return result


print(json.dumps({d:report(Path(d)) for d in sys.argv[1:]}, indent=2))

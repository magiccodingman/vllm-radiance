"""Align R9700 telemetry to wave_start, or estimate older back-to-back waves from lane end."""
import json
import statistics
import sys
from pathlib import Path


def align(root):
    samples = list(map(json.loads, (root / "clocks.jsonl").read_text().splitlines()))
    ts = {key: float(t) for t, key in
          (s.split() for s in (root / "session-timing.tsv").read_text().splitlines())}
    for file in sorted(root.glob("a?/rows")):
        lane = file.parent.name
        end = ts.get(lane + "-end")
        if not end:
            continue
        end -= .05
        waves = list(map(json.loads, file.read_text().splitlines()))
        for i in reversed(range(len(waves))):
            wave = waves[i]
            start = wave.get("wave_start", end - wave["elapsed"])
            batch = [cards for t, cards in samples if start < t < start + wave["elapsed"]]
            end = start
            if not batch:
                continue
            devices = []
            for gpu in zip(*batch):
                device = {}
                for col, key, scale in zip(zip(*gpu),
                        ("core_MHz", "memory_MHz", "watts", "junction_C", "busy_pct"),
                        (1e6, 1e6, 1e6, 1000, 1)):
                    values = [int(x)/scale for x in col if x is not None]
                    if values:
                        device[key] = round(statistics.mean(values), 2)
                device["link"] = sorted(set(str(x[5:7]) for x in gpu))
                device["dpm"] = sorted({line for x in gpu if len(x)>7
                                        for line in (x[7] or "").splitlines() if "*" in line})
                devices.append(device)
            yield dict(run=root.name, lane=lane, index=i, estimated="wave_start" not in wave,
                       samples=len(batch), cards=devices)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for row in align(Path(name)):
            print(json.dumps(row))

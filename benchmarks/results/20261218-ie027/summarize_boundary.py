"""Compact fresh-context capacity receipts, retaining prompt and output fingerprints."""
import hashlib
import json
from pathlib import Path
import sys


def summarize(root):
    times = {}
    for line in (root / "session-timing.tsv").read_text().splitlines():
        timestamp, event = line.split()
        times[event] = float(timestamp)
    samples = [line.split() for line in (root / "boundary-vram.tsv").read_text().splitlines()]
    waves = []
    for name in ("1-solo", "2-first", "2-second", "2-third"):
        data = (root / "parameter" / (name + ".json")).read_bytes()
        wave = json.loads(data)
        wave["sha256"] = hashlib.sha256(data).hexdigest()
        start, end = times[name + "-start"], times[name + "-end"]
        readings = [row for row in samples if start <= float(row[0]) <= end]
        wave["vram_samples"] = len(readings)
        wave["peak_vram_bytes"] = {
            pci: max(int(row[i]) for row in readings)
            for i, pci in enumerate(("0000:03:00.0", "0000:06:00.0"), 1)
        }
        for row in wave["requests"]:
            times_s = [t for t, _ in row.pop("chunks", [])]
            if times_s:
                row["last_chunk_s"] = times_s[-1]
                row["max_inter_chunk_s"] = max(
                    (b - a for a, b in zip(times_s, times_s[1:])), default=None
                )
        wave["server_metric_deltas"] = {
            k: v for k, v in wave["server_metric_deltas"].items()
            if "_bucket{" not in k
        }
        waves.append(wave)
    return {"run": root.resolve().name, "waves": waves}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))

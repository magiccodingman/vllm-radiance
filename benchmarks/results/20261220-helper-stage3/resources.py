"""Reduce one-second whole-host counters. Never attribute other I/O to Engram."""
import json
from pathlib import Path
import sys


def summarize(root):
    stamps = {name: float(t) for t, name in (
        line.split() for line in (root / "session-timing.tsv").read_text().splitlines()
    )}
    samples = [json.loads(line) for line in (root / "resources.jsonl").read_text().splitlines()]
    result = {}
    for name, left, right in (("load", "draft-start", "draft-ready"),
                              ("smoke_and_chat", "draft-ready", "short-end"),
                              ("capacity", "short-end", "draft-stop")):
        span = [s for s in samples if stamps[left] <= s["t"] < stamps[right]]
        a, b = span[0], span[-1]
        reads = b["disk_reads"] - a["disk_reads"]
        cpu = [int(y) - int(x) for x, y in zip(a["cpu"], b["cpu"])]
        duration = b["t"] - a["t"]
        result[name] = dict(
            measured_s=duration, samples=len(span),
            peak_vram_bytes=[max(s["cards"][i]["mem_info_vram_used"] for s in span) for i in (0, 1)],
            avg_busy_pct=[sum(s["cards"][i]["gpu_busy_percent"] for s in span) / len(span)
                          for i in (0, 1)],
            min_mem_available_kib=min(s["kib"]["MemAvailable"] for s in span),
            max_anon_kib=max(s["kib"]["AnonPages"] for s in span),
            swap_in_out_pages=[y - x for x, y in zip(a["swap_pages"], b["swap_pages"])],
            host_cpu_busy_fraction=1 - sum(cpu[3:5]) / sum(cpu),
            disk_reads=reads, disk_read_bytes=(b["sectors"] - a["sectors"]) * 512,
            disk_read_ms_avg=(b["read_ms"] - a["read_ms"]) / reads if reads else None,
            disk_peak_inflight=max(s["inflight"] for s in span),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))

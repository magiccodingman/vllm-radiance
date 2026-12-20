"""Read-only sampler for one bounded dual R9700 session on ai-deploy."""
import json
from pathlib import Path
import sys
import time

CARDS = [Path(f"/sys/bus/pci/devices/0000:{bus}:00.0") for bus in ("03", "06")]


def gpu(card):
    return {k: int((card / k).read_text()) for k in
            ("mem_info_vram_used", "gpu_busy_percent", "mem_busy_percent")}


def counters():
    mem = {k.rstrip(":"): int(v) for k, v, *_ in
           (line.split() for line in Path("/proc/meminfo").read_text().splitlines())}
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    disk = Path("/sys/block/nvme1n1/stat").read_text().split()
    return dict(t=time.monotonic(), cards=[gpu(card) for card in CARDS],
                kib={k: mem[k] for k in ("MemAvailable", "AnonPages", "Shmem",
                                         "Cached", "Mlocked", "SwapFree")},
                swap_pages=[int(vm[k]) for k in ("pswpin", "pswpout")],
                disk_reads=int(disk[0]), sectors=int(disk[2]), read_ms=int(disk[3]),
                inflight=int(disk[8]), cpu=Path("/proc/stat").open().readline().split()[1:9])


if __name__ == "__main__":
    run = Path(sys.argv[1])
    start = time.monotonic()
    with (run / "resources.jsonl").open("x") as log:
        while time.monotonic() - start < 1500 and "restore_begin" not in (
            run / "session-timing.tsv"
        ).read_text():
            print(json.dumps(counters()), file=log, flush=True)
            time.sleep(1)

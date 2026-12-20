"""Collect monotonic host and PCI-scoped memory samples without a GPU management process."""

import argparse
import json
from pathlib import Path
import time


GPU_PCI = ("0000:03:00.0", "0000:06:00.0")
MEMINFO = ("MemAvailable:", "SwapFree:", "SwapTotal:", "Shmem:", "AnonPages:")


def sample(proc=Path("/proc"), pci=Path("/sys/bus/pci/devices")):
    mem = {}
    for line in (proc / "meminfo").read_text().splitlines():
        field, amount, *_ = line.split()
        if field in MEMINFO:
            mem[field.rstrip(":")] = int(amount)
    gpu = {}
    for address in GPU_PCI:
        device = pci / address
        if (device / "vendor").read_text().strip() != "0x1002":
            raise ValueError(f"expected AMD device at {address}")
        gpu[address] = {
            key: int((device / f"mem_info_{key}").read_text())
            for key in ("vram_used", "vram_total", "gtt_used")
        }
    return {
        "monotonic_ns": time.monotonic_ns(),
        "meminfo_kib": mem,
        "gpu_bytes": gpu,
        "cpu_ticks": [int(value) for value in (proc / "stat").read_text().splitlines()[0].split()[1:9]],
        "pressure": {
            name: (proc / "pressure" / name).read_text().splitlines()
            for name in ("memory", "io")
        },
        "disk_counters": {
            values[2]: [int(value) for value in values[3:]]
            for line in (proc / "diskstats").read_text().splitlines()
            if (values := line.split())[2].startswith("nvme")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=1200)
    args = parser.parse_args()
    if not 0.5 <= args.interval <= 10 or not 0 < args.duration <= 1500:
        parser.error("sampler requires a bounded interval and lifetime")
    stop = time.monotonic() + args.duration
    with (args.run_root / "resource-samples.jsonl").open("x", buffering=1) as stream:
        while time.monotonic() < stop and not (args.run_root / "exit-status.txt").exists():
            print(json.dumps(sample(), separators=(",", ":")), file=stream)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()

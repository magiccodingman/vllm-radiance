#!/usr/bin/env python3
"""Sample AMD GPU and host memory telemetry into JSON Lines."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


running = True


def stop(_signum: int, _frame: object) -> None:
    global running
    running = False


def meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            key, raw = line.split(":", 1)
            parts = raw.strip().split()
            if parts:
                values[key] = int(parts[0]) * 1024
    return {
        "total_bytes": values.get("MemTotal", 0),
        "available_bytes": values.get("MemAvailable", 0),
        "swap_total_bytes": values.get("SwapTotal", 0),
        "swap_free_bytes": values.get("SwapFree", 0),
    }


def r9700_clock_inputs(addresses: list[str], *, pci_root: Path = Path("/sys/bus/pci/devices")):
    """Resolve physical gfx1201 benchmark devices before a measured wave starts."""
    if len(set(addresses)) != len(addresses) or not addresses:
        raise ValueError("Supply distinct physical R9700 PCI addresses")
    inputs = {}
    for address in addresses:
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", address):
            raise ValueError(f"Invalid PCI address: {address}")
        device = pci_root / address
        if ((device / "vendor").read_text().strip(), (device / "device").read_text().strip()) != (
                "0x1002", "0x7551"):
            raise ValueError(f"Unexpected PCI device at {address}")
        sensors = {}
        for label in device.glob("hwmon/hwmon*/freq*_label"):
            name = label.read_text().strip()
            if name in {"sclk", "mclk"}:
                if name in sensors:
                    raise ValueError(f"Ambiguous {name} clock at {address}")
                sensors[name] = label.with_name(label.name.replace("_label", "_input"))
        if sensors.keys() != {"sclk", "mclk"}:
            raise ValueError(f"Missing clock sensor at {address}")
        inputs[address] = sensors
    return inputs


def sample_r9700_clocks(inputs):
    """Bracket read-only hwmon observations on the benchmark host's monotonic clock."""
    begin = time.monotonic()
    values = {pci: {clock: int(path.read_text()) for clock, path in sensors.items()}
              for pci, sensors in inputs.items()}
    if any(hz < 0 for device in values.values() for hz in device.values()):
        raise ValueError("Hardware clock sensor returned a negative frequency")
    return {"begin_monotonic_s": begin, "end_monotonic_s": time.monotonic(), "hz": values}


def decode_clock_samples(samples, first, last):
    """Only attribute reads entirely inside this request's observed decode interval."""
    if first > last:
        raise ValueError("Reversed decode window")
    return [s for s in samples if first <= s["begin_monotonic_s"] <= s["end_monotonic_s"] <= last]


def gpu_metrics() -> list[dict[str, str]]:
    command = [
        "rocm-smi",
        "--showuse",
        "--showmeminfo",
        "vram",
        "--showpower",
        "--showtemp",
        "--showclocks",
        "--csv",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    lines = [line for line in completed.stdout.splitlines() if line.startswith(("device,", "card"))]
    if not lines:
        return []
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as handle:
        while running:
            sample = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "epoch_seconds": time.time(),
                "host_memory": meminfo(),
                "gpus": gpu_metrics(),
            }
            handle.write(json.dumps(sample, sort_keys=True) + "\n")
            handle.flush()
            deadline = time.monotonic() + args.interval
            while running and time.monotonic() < deadline:
                time.sleep(min(0.2, deadline - time.monotonic()))


if __name__ == "__main__":
    main()

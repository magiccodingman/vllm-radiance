"""Bounded research prefetch of complete non-Engram Qwen4 weight shards."""

import argparse
import stat
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time


INDEX_SHA256 = "5c20441039bdca3d6c65740031599caac41ad2668915840677834a60d5c6e784"
MIB = 1024**2
MAX_BYTES = 6 * 1024**3
BLOCK_BYTES = 8 * MIB
RATE_BYTES = 512 * MIB


def eligible_shards(raw_index):
    if sha256(raw_index).hexdigest() != INDEX_SHA256:
        raise ValueError("unsupported checkpoint index")
    index = json.loads(raw_index)["weight_map"]
    excluded = set()
    shards = set()
    for name, shard in index.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {shard!r}")
        shards.add(shard)
        if ".ngram_embedding.shard_" in name:
            excluded.add(shard)
    return sorted(shards - excluded)


def snapshot(paths):
    values = subprocess.check_output(
        ["fincore", "-b", "-n", "-o", "RES,SIZE,FILE", *paths], text=True,
    )
    results = {}
    for line in values.splitlines():
        resident, size, name = line.split(maxsplit=2)
        results[name] = {"resident_bytes": int(resident), "file_bytes": int(size)}
    if set(results) != set(paths):
        raise ValueError("filesystem residency results do not cover the planned shards")
    return results


def have_headroom(stop):
    if stop.exists():
        return False
    with open("/proc/meminfo", encoding="ascii") as memory:
        available_kib = next(int(line.split()[1]) for line in memory
                             if line.startswith("MemAvailable:"))
    with open("/proc/pressure/memory", encoding="ascii") as pressure:
        full_avg10 = next(float(line.split()[1].split("=")[1]) for line in pressure
                          if line.startswith("full "))
    return available_kib >= 16 * 1024**2 and full_avg10 < 5


def run(root, stop):
    paths = [str(root / name) for name in eligible_shards(
        (root / "model.safetensors.index.json").read_bytes()
    )]
    device = root.stat().st_dev
    for path in paths:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_dev != device:
            raise ValueError(f"shard must be a regular file on the model mount: {path}")
    before = snapshot(paths)
    started = time.monotonic()
    read_bytes = 0
    selected = []
    capped = False
    for path in paths:
        if before[path]["resident_bytes"] == before[path]["file_bytes"]:
            continue
        amount = 0
        with open(path, "rb", buffering=0) as file:
            while (read_bytes < MAX_BYTES and amount < before[path]["file_bytes"]
                    and have_headroom(stop)):
                size = min(BLOCK_BYTES, MAX_BYTES - read_bytes,
                           before[path]["file_bytes"] - amount)
                chunk = file.read(size)
                if not chunk:
                    break
                amount += len(chunk)
                read_bytes += len(chunk)
                due = started + read_bytes / RATE_BYTES
                time.sleep(max(0, due - time.monotonic()))
        if amount:
            selected.append({"shard": Path(path).name, "requested_bytes": amount})
        if not have_headroom(stop) or read_bytes >= MAX_BYTES:
            capped = True
            break
    ended = time.monotonic()
    after = snapshot(paths)
    return {
        "wall_s": ended - started,
        "requested_read_bytes": read_bytes,
        "max_requested_bytes": MAX_BYTES,
        "pace_bytes_per_second": RATE_BYTES,
        "capped_or_guard_stopped": capped,
        "shards": selected,
        "eligible_resident_before_bytes": sum(row["resident_bytes"] for row in before.values()),
        "eligible_resident_after_bytes": sum(row["resident_bytes"] for row in after.values()),
        "mount_device": os.stat(root).st_dev,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stop_marker", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.stop_marker), indent=2))


if __name__ == "__main__":
    main()

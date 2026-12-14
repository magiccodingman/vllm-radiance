"""Summarize two starts of one local surrogate with observed file residency."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from profile_startup import summarize, timestamp


def file_residency(path):
    resident, pages, size = map(int, path.read_text().split())
    if not 0 <= resident <= size or not size or pages < 0:
        raise ValueError(f"invalid file residency: {path}")
    return {"resident_bytes": resident, "resident_pages": pages, "file_bytes": size,
            "resident_fraction": resident / size}


def disk_counters(path, device):
    for line in path.read_text().splitlines():
        _, _, name, *counters = line.split()
        if name == device:
            return {"read_ios": int(counters[0]), "read_bytes": int(counters[2]) * 512}
    raise ValueError(f"device {device} absent from {path}")


def load_arm(root, arm, device):
    path = root / arm
    start = timestamp((path / "container-start.txt").read_text().strip())
    raw_log = (path / "server.log").read_bytes()
    startup = summarize(raw_log, start, arm)
    backends = {backend: int(count) for count, backend in re.findall(
        r"attention\s+\|\s+(\d+)\s+\|\s+(\w+)\s+\|",
        raw_log.decode(errors="replace"),
    )}
    if not {"GDN_ATTN", "ROCM_AITER_UNIFIED_ATTN"} <= backends.keys():
        raise ValueError("required surrogate attention dispatch was not reported")
    paired_counters = (disk_counters(path / name, device) for name in (
        "disk-before.txt", "disk-ready.txt",
    ))
    before, after = paired_counters
    delta = {key: after[key] - before[key] for key in before}
    if min(delta.values()) < 0:
        raise ValueError("device counters reset during an arm")
    smoke = json.loads((path / "smoke.json").read_text())
    answer = {key: smoke[key] for key in ("token_ids", "logprobs", "finish_reason")}
    return {
        "arm": arm,
        "startup": startup,
        "observed_attention_backends": backends,
        "cache_before": file_residency(path / "cache-before.txt"),
        "cache_after": file_residency(path / "cache-after.txt"),
        "device_wide_io_delta": delta,
        "smoke_health_wait_s": smoke["health_wait_s"],
        "smoke_completion_s": smoke["completion_s"],
        "output_sha256": hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-device", required=True)
    args = parser.parse_args()
    arms = [load_arm(args.root, arm, args.model_device) for arm in ("first", "second")]
    if arms[0]["output_sha256"] != arms[1]["output_sha256"]:
        raise ValueError("exact token or logprob smoke output differed across boots")
    identity = (args.root / "model-before.txt").read_text()
    if identity != (args.root / "model-after.txt").read_text():
        raise ValueError("model shard identity differed across boots")
    print(json.dumps({
        "run": args.root.name,
        "model_device": args.model_device,
        "model_metadata_sha256": (args.root / "model-metadata.sha256").read_text().splitlines(),
        "shard_stat_identity": identity.strip(),
        "observed_exact_output": True,
        "device_io_scope": "system-wide on model block device, through smoke",
        "arms": arms,
    }, indent=2))


if __name__ == "__main__":
    main()

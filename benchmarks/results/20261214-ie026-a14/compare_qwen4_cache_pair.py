"""Summarize the fresh/retained Qwen4 artifact-cache session."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from compare_surrogate_startups import disk_counters
from profile_startup import summarize, timestamp


def weights(path):
    rows = [line.split(maxsplit=2) for line in path.read_text().splitlines()]
    if len(rows) != 33 or len({row[2] for row in rows}) != 33:
        raise ValueError("expected 33 distinct checkpoint shards")
    page_size = os.sysconf("SC_PAGE_SIZE")
    counters = [(int(row[0]), int(row[1])) for row in rows]
    if any(size <= 0 or not 0 <= resident <= ((size + page_size - 1) // page_size) * page_size
           for resident, size in counters):
        raise ValueError("file residency outside measured file size")
    # fincore includes the full final page of a resident file.
    resident = sum(min(resident, size) for resident, size in counters)
    size = sum(size for _, size in counters)
    return {"resident_bytes": resident, "file_bytes": size, "resident_fraction": resident / size}


def marks(path):
    return {stage: float(value) for value, stage in
            (line.split() for line in path.read_text().splitlines())}


def arm(root, name, device):
    path = root / name
    time = marks(path / "timing.tsv")
    before = disk_counters(path / "disk-before.tsv", device)
    ready = disk_counters(path / "disk-ready.tsv", device)
    log = (path / "server.log").read_bytes()
    startup = summarize(log, timestamp((path / "container-start.txt").read_text().strip()), name)
    delta = {key: ready[key] - before[key] for key in before}
    if min(delta.values()) < 0:
        raise ValueError("device counters reset")
    return {
        "arm": name,
        "startup": startup,
        "weight_residency_before": weights(path / "weights-before.tsv"),
        "weight_residency_after": weights(path / "weights-after.tsv"),
        "device_wide_io_until_bracket": delta,
        "launch_to_smoke_s": round(time["health_smoke_end"] - time["launch_begin"], 2),
        "launch_to_bracket_s": round(time["bracket_begin"] - time["launch_begin"], 2),
        "launch_to_stop_s": round(time["stop_end"] - time["launch_begin"], 2),
        "wire_sha256": {
            wave: sha256((path / "panel-1" / (wave + ".json")).read_bytes()).hexdigest()
            for wave in ("off-before", "on", "off-after")
        },
        "artifact_bytes_after": int((path / "artifact-size.tsv").read_text().split()[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-device", required=True)
    parser.add_argument("--fresh-session", type=Path,
                        help="preserved first-arm session when restoration separated the arms")
    args = parser.parse_args()
    root = args.root
    cold, warm = [arm(root, name, args.model_device) for name in ("fresh", "retained")]
    if cold["wire_sha256"] != warm["wire_sha256"]:
        raise ValueError("startup arms returned different frozen wires")
    inventory = (root / "artifacts-retained.sha256").read_bytes()
    time = marks(root / "session-timing.tsv")
    print(json.dumps({
        "run": root.name,
        "warm_artifact_manifest_sha256": sha256(inventory).hexdigest(),
        "warm_artifact_file_count": len(inventory.splitlines()),
        "arms": [cold, warm],
        "final_restore_s": round(time["restore_end"] - time["restore_begin"], 2),
        "reported_session_s": round(time["restore_end"] - time["old_stop_begin"], 2),
        "session_layout": (
            "separate guarded leases and restoration" if args.fresh_session else "single guarded lease"
        ),
        **({"fresh_session": args.fresh_session.name,
            "fresh_session_timing": marks(args.fresh_session / "session-timing.tsv")}
           if args.fresh_session else {}),
        "limitations": [
            "single order; filesystem page cache and compiler artifacts may warm together",
            "device I/O counters include unrelated system I/O",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()

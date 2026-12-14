"""Extract attributed startup spans from one container's timestamped logs."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


MARKERS = {
    "api_args_logged": re.compile(r"non-default args:"),
    "architecture_resolved": re.compile(r"Resolved architecture:"),
    "aiter_import_logged": re.compile(r"\[aiter\] import \[module_aiter_core\]"),
    "worker_group_declared": re.compile(r"DP group leader:.*world_size="),
    "rank_init_logged": re.compile(r"world_size=\d+ rank=\d+ local_rank=\d+"),
    "model_construction": re.compile(r"Initializing model took ([\d.]+) seconds"),
    "weights": re.compile(r"Loading weights took ([\d.]+) seconds"),
    "rank_model_load": re.compile(r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds"),
    "engine_profile_cache_warmup": re.compile(
        r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s"
        r"(?: \(compilation: ([\d.]+) s\))?"
    ),
    "http_ready_logged": re.compile(r"Application startup complete\.\s*$"),
}


LOAD_PHASE = re.compile(
    r"Worker_TP(?P<rank>[0-9]+) .*Radiance startup phase=(?P<phase>[a-z_]+) "
    r"wall_s=(?P<wall>[\d.]+) cpu_s=(?P<cpu>[\d.]+) "
    r"minflt=(?P<minor>\d+) majflt=(?P<major>\d+) process_read_bytes=(?P<read>\d+)"
)


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("timestamps must identify their offset")
    return result


def summarize(raw, started, profile):
    events = {}
    for line in raw.decode(errors="replace").splitlines():
        stamp, _, message = line.partition(" ")
        phase = LOAD_PHASE.search(message)
        if phase:
            offset = (timestamp(stamp) - started).total_seconds()
            if offset >= 0:
                events.setdefault("rank_loader_phases", []).append({
                    "since_container_start_s": round(offset, 6),
                    "rank": int(phase["rank"]),
                    "phase": phase["phase"],
                    "wall_s": float(phase["wall"]),
                    "cpu_s": float(phase["cpu"]),
                    "minor_faults": int(phase["minor"]),
                    "major_faults": int(phase["major"]),
                    "process_read_bytes": int(phase["read"]),
                })
        for name, pattern in MARKERS.items():
            match = pattern.search(message)
            if match is None:
                continue
            offset = (timestamp(stamp) - started).total_seconds()
            if offset < 0:
                continue
            event = {"since_container_start_s": round(offset, 6)}
            if match.groups():
                event["reported_s"] = float(match[1])
            if name == "engine_profile_cache_warmup" and match[2] is not None:
                event["compilation_included_s"] = float(match[2])
            events.setdefault(name, []).append(event)
    if len(events.get("http_ready_logged", ())) != 1:
        raise ValueError("select exactly one complete server startup")
    return {
        "profile": profile,
        "container_started_at": started.isoformat(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "events": events,
        "unattributed": [
            "checkpoint I/O vs deserialization vs upload vs weight transformations",
            "allocation vs profiling vs warmup inside the bundled engine timer",
            "GPU active time and cache state",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--started-at", required=True, type=timestamp)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    result = summarize(args.log.read_bytes(), args.started_at, args.profile)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

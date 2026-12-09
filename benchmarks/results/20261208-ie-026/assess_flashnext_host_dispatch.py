"""Verify archived Flash-Next wire fidelity and paired host-trace coverage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from flashnext_host_dispatch_trace import ARCHIVED_GEOMETRY, MAX_EVENTS, MAX_STEPS

ARCHIVED = {
    "sequence-0-512.json": {"token_ids", "text", "finish_reason", "stop_reason"},
    "sequence-1-json.json": {"message", "finish_reason", "stop_reason"},
    "sequence-n9-continuous.json": {"token_ids", "text", "finish_reason", "stop_reason", "logprobs"},
}


def check_wires(root):
    untagged = [json.loads(line) for line in (root/"flash-next-wires.jsonl").read_text().splitlines()]
    tagged = json.loads((root/"flash-next-archived-trace.json").read_bytes())
    if (len(untagged) != len(ARCHIVED) or {row["fixture"] for row in untagged} != ARCHIVED.keys()
            or tagged["fixture"] != "sequence-n9-continuous.json"
            or any(row["wire_passed"] is not True
                   or row["equal"].keys() != ARCHIVED[row["fixture"]]
                   or any(value is not True for value in row["equal"].values())
                   for row in (*untagged, tagged))):
        raise ValueError("frozen trace-off or trace-on wire changed")
    return untagged, tagged


def assess_path(root):
    untagged, tagged = check_wires(root)
    files = set((root / "trace").glob("path-*.json"))
    expected = {root / "trace" / f"path-rank{rank}-step0-{phase}.json"
                for rank in (0, 1) for phase in ("entered", "returned")}
    if files != expected:
        raise ValueError("Flash-Next prefill paths are missing or duplicated")
    ranks = []
    for rank in (0, 1):
        phases = []
        for phase in ("entered", "returned"):
            path = root / "trace" / f"path-rank{rank}-step0-{phase}.json"
            stat = path.stat()
            if stat.st_mode & 0o077 or not 0 < stat.st_size <= 512:
                raise ValueError("Flash-Next path receipt exceeded its privacy or size bound")
            row = json.loads(path.read_bytes())
            if (row.pop("phase") != phase or row["rank"] != rank or row["step"] != 0
                    or row["mode"] not in {"NONE", "PIECEWISE", "FULL"}
                    or row["unpadded"] != 65 or row["padded"] < 65
                    or type(row["ubatched"]) is not bool):
                raise ValueError("Invalid Flash-Next prefill path receipt")
            phases.append(row)
        if phases[0] != phases[1]:
            raise ValueError("Flash-Next forward return differs from entry")
        ranks.append(phases[0])
    if any(ranks[0][key] != ranks[1][key] for key in ("mode", "unpadded", "padded", "ubatched")):
        raise ValueError("Flash-Next worker paths are not matched")
    return dict(image=(root / "target/image-id.txt").read_text().strip(),
                wire_off=untagged, wire_on=tagged, paths=ranks,
                provenance="V2 worker host forward path only")


def assess(root, *, first_decode=False, first_prefill=False, observer=None):
    untagged, tagged = check_wires(root)
    records = {}
    for path in sorted((root/"trace").glob("host-rank*-step*.json")):
        stat = path.stat()
        if stat.st_mode & 0o077 or not 0 < stat.st_size <= 2 * 1024**2:
            raise ValueError("trace outside its size or privacy bound")
        payload = path.read_bytes()
        row = json.loads(payload)
        rank, step = row["rank"], row["step"]
        key = rank, step
        if (rank not in (0, 1) or type(step) is not int or not 0 <= step < MAX_STEPS
                or path.name != f"host-rank{rank}-step{step}.json" or key in records
                or row["scope"] != "CPU operators"
                or (observer is not None and row.get("observer") != observer) or not 1 <= row["host_events"] <= MAX_EVENTS
                or not 0 < len(row["top_level"]) <= row["host_events"]):
            raise ValueError("trace rank, step, or operator inventory invalid")
        records[key] = dict(
            rank=rank, step=step, observer=row.get("observer"), scheduled_tokens=row["scheduled_tokens"],
            trace_sha256=sha256(payload).hexdigest(), events=row["host_events"],
            top_level_counts=dict(Counter(row["top_level"])),
        )
    if first_decode and first_prefill:
        raise ValueError("Select one Flash-Next trace phase")
    expected = (0,) if first_prefill else (1,) if first_decode else tuple(range(MAX_STEPS))
    if records.keys() != {(rank, step) for rank in (0, 1) for step in expected}:
        raise ValueError("archived tagged trace does not cover all worker steps")
    for rank in (0, 1):
        if any(records[rank, step]["scheduled_tokens"] != ARCHIVED_GEOMETRY[step]
               for step in expected):
            raise ValueError("archived tagged trace geometry changed")
    return {"image": (root/"target/image-id.txt").read_text().strip(),
            "wire_off": untagged, "wire_on": tagged, "records": list(records.values()),
            "provenance": "CPU operator dispatch only"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--first-decode", action="store_true")
    phase.add_argument("--first-prefill", action="store_true")
    phase.add_argument("--path-only", action="store_true")
    p.add_argument("--observer", choices=("legacy-cpu", "kineto-cpu"))
    args = p.parse_args()
    result = assess_path(args.root) if args.path_only else assess(
        args.root, first_decode=args.first_decode, first_prefill=args.first_prefill, observer=args.observer)
    print(json.dumps(result, indent=2))

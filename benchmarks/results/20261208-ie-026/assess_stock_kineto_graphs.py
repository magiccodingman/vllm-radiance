#!/usr/bin/env python3
"""Correlate HIP graph dispatches and GPU kernels in retained Kineto traces."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def interval_union_us(events):
    upper = float("-inf")
    total = 0.0
    for start, end in sorted((e["ts"], e["ts"] + e["dur"]) for e in events):
        total += max(0.0, end - max(start, upper))
        upper = max(upper, end)
    return total


def assess(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    launches = [e for e in events if e.get("cat") == "cuda_runtime" and e["name"] == "hipGraphLaunch"]
    target = [e for e in events if e.get("cat") == "user_annotation"
              and e["name"] == "execute_context_0(0)_generation_1(4)"]
    kernels = defaultdict(list)
    for event in events:
        if event.get("cat") == "kernel":
            kernels[event["args"]["correlation"]].append(event)
    if not launches or not target:
        raise ValueError("Trace is missing graph launches or target execution scopes")
    rows = []
    seen = set()
    for launch in sorted(launches, key=lambda event: event["ts"]):
        correlation = launch["args"]["correlation"]
        if correlation in seen or not kernels[correlation]:
            raise ValueError(f"Duplicate or unmatched graph launch {correlation}")
        seen.add(correlation)
        dispatched = kernels[correlation]
        collectives = [k for k in dispatched if k["name"].startswith("ncclDevKernel")]
        streams = defaultdict(list)
        for k in dispatched:
            streams[k["args"]["stream"]].append(k)
        rows.append({
            "correlation": correlation,
            "inside_target_execute": any(
                scope["pid"] == launch["pid"] and scope["tid"] == launch["tid"]
                and scope["ts"] <= launch["ts"] < scope["ts"] + scope["dur"] for scope in target
            ),
            "runtime_call_us": launch["dur"],
            "gpu_kernel_count": len(dispatched),
            "stream_kernel_counts": {stream: len(items) for stream, items in sorted(streams.items())},
            "gpu_kernel_span_us": max(e["ts"] + e["dur"] for e in dispatched) - min(e["ts"] for e in dispatched),
            "gpu_kernel_union_us": interval_union_us(dispatched),
            "nccl_kernel_count": len(collectives),
            "nccl_kernel_union_us": interval_union_us(collectives),
        })
    if sum(row["inside_target_execute"] for row in rows) != len(target):
        raise ValueError("Expected one target-scope graph launch per invocation")
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "graphs": rows,
        "gpu_kernels_without_graph_launch": sum(len(items) for cid, items in kernels.items() if cid not in seen),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({"ranks": [assess(p) for p in args.traces]}, indent=2))


if __name__ == "__main__":
    main()

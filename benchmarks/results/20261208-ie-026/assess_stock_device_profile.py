#!/usr/bin/env python3
"""Check GPU-only Kineto capture fidelity and graph association."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from assess_stock_abba import load_wave
from assess_stock_decode_clocks import server_phases

# Diagnostic admission only. This is not a production performance gate.
MAX_RELATIVE_DECODE_SHIFT = 0.05


def inspect_trace(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    categories = Counter(e.get("cat") or "uncategorized" for e in events)
    launches = [e for e in events if e.get("cat") == "cuda_runtime" and e["name"] == "hipGraphLaunch"]
    target_scopes = [e for e in events if e.get("cat") == "user_annotation"
                     and e["name"].startswith("execute_context_")]
    kernels = Counter(e.get("args", {}).get("correlation") for e in events if e.get("cat") == "kernel")
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "trace_categories": dict(categories),
        "hip_graph_runtime_calls": len(launches),
        "graph_correlated_kernels": sum(kernels[e["args"]["correlation"]] for e in launches),
        "target_host_scopes": len(target_scopes),
    }


def assess(run):
    directory = run / "a1"
    baseline, traced = [load_wave(directory / f"2048-c1-r{i}.json") for i in (1, 2)]
    baseline["server_phases"], traced["server_phases"] = [server_phases(directory, i) for i in (1, 2)]
    fields = ("prompt_ids", "output_ids", "counters")
    exact = {field: traced[field] == baseline[field] for field in fields}
    exact["draft_rounds"] = traced["server_phases"]["draft_rounds"] == baseline["server_phases"]["draft_rounds"]
    shift = (traced["decode_tps"] - baseline["decode_tps"]) / baseline["decode_tps"]
    ranks = [inspect_trace(p) for p in sorted((run / "traces").glob("*.gz"))]
    if len(ranks) != 2:
        raise ValueError(f"Expected two rank traces, found {len(ranks)}")
    return {
        "run": run.name,
        "baseline": baseline,
        "traced": traced,
        "exact": exact,
        "relative_decode_shift": shift,
        "max_relative_decode_shift": MAX_RELATIVE_DECODE_SHIFT,
        "request_fidelity": all(exact.values()) and abs(shift) <= MAX_RELATIVE_DECODE_SHIFT,
        "ranks": ranks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run), indent=2))


if __name__ == "__main__":
    main()

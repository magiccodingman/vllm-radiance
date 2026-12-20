#!/usr/bin/env python3
"""Attribute GPU dispatch to selected ROCTx regions via HIP correlation IDs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def assess(blob, prefix):
    traces = json.loads(blob)["rocprofiler-sdk-tool"]
    result = []
    for trace in traces:
        markers = {m["key"]: m["value"] for m in trace["strings"]["marker_api"]
                   if m["value"].startswith(prefix)}
        regions = {key: Counter() for key in markers}
        if not regions:
            continue
        rows = trace["buffer_records"]
        if not set(markers) <= {m["correlation_id"]["internal"] for m in rows["marker_api"]}:
            raise ValueError("selected dispatch marker record missing")
        parents = {h["correlation_id"]["internal"]: h["correlation_id"]["ancestor"]
                   for h in rows["hip_api"] if "ancestor" in h["correlation_id"]}
        symbols = {k["kernel_id"]: k["kernel_name"] for k in trace["kernel_symbols"]}
        unassociated = 0
        for dispatch in rows["kernel_dispatch"]:
            corr = dispatch["correlation_id"]["internal"]
            visited = set()
            while corr not in regions and corr in parents and corr not in visited:
                visited.add(corr)
                corr = parents[corr]
            if corr not in regions:
                unassociated += 1
                continue
            info = dispatch["dispatch_info"]
            grid = tuple(info["grid_size"][axis] for axis in ("x", "y", "z"))
            workgroup = tuple(info["workgroup_size"][axis] for axis in ("x", "y", "z"))
            regions[corr][(symbols[info["kernel_id"]], grid, workgroup)] += 1
        result.append({
            "unassociated_dispatches": unassociated,
            "regions": [{
                "marker": markers[region],
                "dispatch_count": sum(counts.values()),
                "dispatches": [{"kernel": kernel, "grid": grid, "workgroup": workgroup, "count": count}
                               for (kernel, grid, workgroup), count in sorted(counts.items())],
            } for region, counts in sorted(regions.items())],
        })
    return {"sha256": hashlib.sha256(blob).hexdigest(), "traces": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--prefix", default="radiance-prefill-")
    args = parser.parse_args()
    rows = {p.name: assess(p.read_bytes(), args.prefix) for p in args.paths}
    if not any(row["traces"] for row in rows.values()):
        raise SystemExit("no selected ROCTx regions observed")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

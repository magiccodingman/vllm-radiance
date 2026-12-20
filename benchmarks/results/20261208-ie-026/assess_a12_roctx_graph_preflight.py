"""Verify bounded ROCm graph collection and retain its attribution granularity."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def correlation(record):
    return record["correlation_id"]["internal"]


def assess(root):
    trace, = (root / "trace").glob("*/*_results.json")
    raw = trace.read_bytes()
    session, = json.loads(raw)["rocprofiler-sdk-tool"]
    records = session["buffer_records"]
    agents = {item["id"]["handle"]: item["name"] for item in session["agents"]}
    names = {item["key"]: item["value"] for item in session["strings"]["marker_api"]}
    symbols = {item["kernel_id"]: item["kernel_name"] for item in session["kernel_symbols"]}
    expected_names = {f"a12-rank-{rank}-two-kernels" for rank in (0, 1)}
    if set(names.values()) != expected_names or len(names) != 2:
        raise ValueError("unexpected captured ROCTx marker set")
    if len(records["hip_graph"]) != 6 or len(records["kernel_dispatch"]) != 12:
        raise ValueError("selected regions lost work or included untraced launches")
    groups = []
    devices = set()
    for key, name in sorted(names.items()):
        marker, = (item for item in records["marker_api"] if correlation(item) == key)
        launches = [item for item in records["hip_graph"] if correlation(item) == key]
        dispatches = [item for item in records["kernel_dispatch"] if correlation(item) == key]
        if len(launches) != 3 or len(dispatches) != 6:
            raise ValueError("marker did not account for three complete graph launches")
        ids = {item["graph_exec_id"]["handle"] for item in launches}
        device_ids = {item["agent_id"]["handle"] for item in launches}
        graph_id, = ids
        device, = device_ids
        if agents[device] != "gfx1201" or device in devices:
            raise ValueError("marker is not attributable to a distinct R9700")
        devices.add(device)
        for item in launches:
            if item["kernel_dispatch_count"] != 2:
                raise ValueError("graph launch recorded unexpected dispatch count")
        for item in dispatches:
            if item["graph_exec_id"] != graph_id or item["dispatch_info"]["agent_id"]["handle"] != device:
                raise ValueError("dispatch is outside the marker's graph and device")
        if any(not marker["start_timestamp"] <= item["start_timestamp"]
               <= item["end_timestamp"] <= marker["end_timestamp"] for item in launches + dispatches):
            raise ValueError("activity falls outside synchronized selected region")
        counts = Counter(symbols[item["dispatch_info"]["kernel_id"]] for item in dispatches)
        if sorted(counts.values()) != [3, 3]:
            raise ValueError("unexpected kernel mix inside graph region")
        groups.append(dict(marker=name, graph_exec_id=graph_id, device_agent=device,
                           launches=len(launches), dispatches=len(dispatches), kernel_counts=dict(counts),
                           distinct_internal_correlation_ids=len({correlation(item) for item in launches})))
    outputs = json.loads((root / "device-results.json").read_text())
    if sorted(item["rank"] for item in outputs) != [0, 1] or not all(
            item["off_on_off_outputs_exact"] for item in outputs):
        raise ValueError("traced and untraced arithmetic controls failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    if (root / "exit-status.txt").read_text().strip() != "0" or not (
            stream["done"] and stream["content_chunks"] and stream["finish_events"] == 1):
        raise ValueError("experiment or restoration failed")
    return dict(run=root.name, trace_sha256=hashlib.sha256(raw).hexdigest(),
                trace_bytes=len(raw), groups=groups, arithmetic=outputs, restored_stream=stream)


if __name__ == "__main__":
    print(json.dumps(assess(Path(sys.argv[1])), indent=2))

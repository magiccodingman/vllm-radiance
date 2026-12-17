"""Grade request fidelity and per-target graph attribution on the pinned image."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from assess_a12_roctx_graph_preflight import correlation
from assess_stock_abba import load_wave
from assess_stock_decode_clocks import server_phases
from assess_stock_device_profile import MAX_RELATIVE_DECODE_SHIFT
from assess_stock_iteration_timing import (
    GRAPH, GRAPH_HOST, GRAPH_PHASES, HOST_PHASES, SPLIT,
    apply_graph_splits, apply_host_splits, apply_splits, decode_groups,
)


def union_ns(items):
    upper = 0
    total = 0
    for start, end in sorted((item["start_timestamp"], item["end_timestamp"]) for item in items):
        total += max(0, end - max(start, upper))
        upper = max(upper, end)
    return total


def collect_targets(directory):
    graphs = []
    for path in sorted((directory / "control/traces").glob("**/*_results.json")):
        raw = path.read_bytes()
        for session in json.loads(raw)["rocprofiler-sdk-tool"]:
            markers = {item["key"]: item["value"] for item in session["strings"]["marker_api"]
                       if item["value"].startswith("a12-target-device-")}
            if not markers:
                continue
            records = session["buffer_records"]
            symbols = {item["kernel_id"]: item["kernel_name"] for item in session["kernel_symbols"]}
            for key, name in markers.items():
                launches = [item for item in records["hip_graph"] if correlation(item) == key]
                trace = [item for item in records["kernel_dispatch"] if correlation(item) == key]
                if len(launches) != 1 or not trace:
                    raise ValueError(f"{name} does not uniquely identify a graph replay")
                launch, = launches
                marker, = (item for item in records["marker_api"] if correlation(item) == key)
                graph_id = launch["graph_exec_id"]["handle"]
                device = launch["agent_id"]["handle"]
                if len(trace) != launch["kernel_dispatch_count"] or any(
                        item["graph_exec_id"] != graph_id or item["dispatch_info"]["agent_id"]["handle"] != device
                        or not marker["start_timestamp"] <= item["start_timestamp"]
                        <= item["end_timestamp"] <= marker["end_timestamp"] for item in trace):
                    raise ValueError(f"{name} has incomplete graph dispatch attribution")
                ordered = sorted(trace, key=lambda item: item["start_timestamp"])
                symbol = lambda item: symbols[item["dispatch_info"]["kernel_id"]]
                collectives = [item for item in ordered if "ncclDevKernel" in symbol(item)]
                active_ns = defaultdict(int)
                for item in ordered:
                    active_ns[symbol(item)] += item["end_timestamp"] - item["start_timestamp"]
                span_ns = max(item["end_timestamp"] for item in trace) - ordered[0]["start_timestamp"]
                kernel_union_ns = union_ns(trace)
                graphs.append(dict(
                    marker=name, trace_sha256=hashlib.sha256(raw).hexdigest(), trace_file=path.name,
                    device_agent=device, graph_exec_id=graph_id, kernels=len(trace),
                    graph_span_us=span_ns / 1000,
                    graph_kernel_union_us=kernel_union_ns / 1000,
                    graph_span_outside_kernel_union_us=(span_ns - kernel_union_ns) / 1000,
                    symbol_active_us={name: ns / 1000 for name, ns in active_ns.items()},
                    collective_kernels=len(collectives), collective_union_us=union_ns(collectives) / 1000,
                    symbol_counts=dict(Counter(map(symbol, ordered))),
                    observed_start_order_sha256=hashlib.sha256(
                        "\n".join(map(symbol, ordered)).encode()).hexdigest(),
                ))
    return graphs


def graph_timings(directory):
    path = directory / "server.log"
    blob = path.read_bytes()
    log = blob.decode()
    groups = decode_groups(log, expected_groups=4)
    trailing = groups[-1][-1]["index"] + 1
    extras = [match[0] for pattern in (SPLIT, GRAPH, GRAPH_HOST)
              for match in pattern.finditer(log) if int(match[1]) == trailing]
    if extras and len(extras) != 3:
        raise ValueError("incomplete trailing worker-only timing record")
    for record in extras:
        log = log.replace(record, "", 1)
    apply_splits(log, groups)
    apply_graph_splits(log, groups)
    apply_host_splits(log, groups)
    phases = ("target", "sample_and_draft", *GRAPH_PHASES, *HOST_PHASES)
    return dict(server_log_sha256=hashlib.sha256(blob).hexdigest(),
                trailing_worker_only_records=extras,
                waves=[dict(iterations=len(group), first_decode_replay_ms=group[0]["replay_ms"],
                            first_decode_iteration=group[0]["index"],
                            later_decode_replay_median_ms=median(row["replay_ms"] for row in group[1:]), **{
                    phase: median(row[f"{phase}_ms"] for row in group) for phase in phases
                }) for group in groups])


def assess(root):
    arms = {}
    for label in ("a1", "a2"):
        directory = root / label
        waves = {}
        for repeat in (1, 2, 3):
            path = directory / f"2048-c1-r{repeat}.json"
            if path.is_file():
                row = load_wave(path)
                row["server_phases"] = server_phases(directory, repeat)
                row["draft_rounds"] = row["server_phases"]["draft_rounds"]
                waves[repeat] = row
        graphs = collect_targets(directory)
        markers = sorted(path.name for path in (directory / "control").glob("trace-complete-device-*"))
        receipt = dict(waves=waves, graphs=graphs, trace_completion_markers=markers, admitted=False)
        exit_path = directory / "container-exit.txt"
        final_log = directory / "server-final.log"
        if exit_path.is_file():
            code, oom = exit_path.read_text().split()
            receipt.update(container_exit_code=int(code), container_oom_killed=oom == "true")
        if final_log.is_file():
            receipt["profiler_finalizer_lines"] = [line for line in final_log.read_text().splitlines()
                                                  if "Opened result file:" in line
                                                  or "waiting for " in line and "children to exit" in line]
        if len(waves) == 3:
            receipt["four_token_graph_timings_ms"] = graph_timings(directory)
            fields = ("prompt_ids", "output_ids", "counters", "draft_rounds")
            match = {field: waves[1][field] == waves[2][field] == waves[3][field] for field in fields}
            shift = waves[2]["decode_tps"] / median(waves[n]["decode_tps"] for n in (1, 3)) - 1
            receipt.update(exact=match, relative_decode_shift=shift)
            distinct_rank_markers = {graph["marker"] for graph in graphs} == {
                f"a12-target-device-{rank}-m4-c1" for rank in (0, 1)
            }
            receipt["admitted"] = (all(match.values()) and abs(shift) <= MAX_RELATIVE_DECODE_SHIFT
                                   and distinct_rank_markers and len(graphs) == 2)
        arms[label] = receipt
    matched_untraced = {}
    for repeat in (1, 3):
        if all(repeat in arm["waves"] and "four_token_graph_timings_ms" in arm for arm in arms.values()):
            fast, slow = (arm["waves"][repeat] for arm in arms.values())
            fast_time, slow_time = (arm["four_token_graph_timings_ms"]["waves"][repeat]
                                    for arm in arms.values())
            fields = ("prompt_ids", "output_ids", "counters", "draft_rounds")
            if all(fast[field] == slow[field] for field in fields):
                matched_untraced[repeat] = dict(exact=list(fields),
                                               a2_minus_a1_ms={phase: slow_time[phase] - fast_time[phase]
                                                               for phase in GRAPH_PHASES + HOST_PHASES})
    if all(arm["admitted"] for arm in arms.values()):
        for first, second in zip(*(sorted(arm["graphs"], key=lambda graph: graph["marker"])
                                  for arm in arms.values()), strict=True):
            if first["marker"] != second["marker"]:
                raise ValueError("admitted graph devices differ")
            names = first["symbol_active_us"].keys() | second["symbol_active_us"].keys()
            deltas = sorted(((name, second["symbol_active_us"].get(name, 0)
                              - first["symbol_active_us"].get(name, 0)) for name in names),
                            key=lambda pair: (-abs(pair[1]), pair[0]))
            second["comparison_to_a1"] = dict(
                top_symbol_active_time_deltas_us=dict(deltas[:12]),
                same_symbol_counts=first["symbol_counts"] == second["symbol_counts"],
                same_observed_start_order=(first["observed_start_order_sha256"]
                                           == second["observed_start_order_sha256"]),
                graph_span_delta_us=second["graph_span_us"] - first["graph_span_us"],
                kernel_union_delta_us=second["graph_kernel_union_us"] - first["graph_kernel_union_us"],
                collective_union_delta_us=second["collective_union_us"] - first["collective_union_us"],
            )
    return dict(run=root.name, arms=arms, matched_untraced=matched_untraced,
                max_relative_decode_shift=MAX_RELATIVE_DECODE_SHIFT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root), indent=2))

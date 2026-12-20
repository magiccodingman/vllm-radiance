"""Grade request fidelity and per-target graph attribution on the pinned image."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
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


def collect_targets(directory, *, asynchronous=False):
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
                if not marker["start_timestamp"] <= launch["start_timestamp"] <= launch["end_timestamp"] <= marker["end_timestamp"]:
                    raise ValueError(f"{name} launch escaped its host marker")
                if len(trace) != launch["kernel_dispatch_count"] or any(
                        item["graph_exec_id"] != graph_id or item["dispatch_info"]["agent_id"]["handle"] != device
                        or not launch["start_timestamp"] <= item["start_timestamp"] <= item["end_timestamp"]
                        or (not asynchronous and item["end_timestamp"] > marker["end_timestamp"]) for item in trace):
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
                    graph_dispatches_outside_marker=sum(item["end_timestamp"] > marker["end_timestamp"]
                                                        for item in trace),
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


def graph_timings(directory, *, expected_groups=4, selected_round=1):
    path = directory / "server.log"
    blob = path.read_bytes()
    log = blob.decode()
    groups = decode_groups(log, expected_groups=expected_groups)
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
    if any(len(group) < max(selected_round, 2) for group in groups):
        raise ValueError("missing selected decode round")
    return dict(server_log_sha256=hashlib.sha256(blob).hexdigest(),
                trailing_worker_only_records=extras,
                waves=[dict(iterations=len(group), first_decode_replay_ms=group[0]["replay_ms"],
                            first_decode_iteration=group[0]["index"],
                            selected_round=group[selected_round - 1],
                            total_phase_ms={phase: sum(row[f"{phase}_ms"] for row in group)
                                            for phase in phases},
                            p95_phase_ms={phase: sorted(row[f"{phase}_ms"] for row in group)[
                                ceil(0.95 * len(group)) - 1] for phase in phases},
                            later_decode_replay_median_ms=median(row["replay_ms"] for row in group[1:]), **{
                    phase: median(row[f"{phase}_ms"] for row in group) for phase in phases
                }) for group in groups])


def assess(root, *, asynchronous_round=None):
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
        graphs = collect_targets(directory, asynchronous=asynchronous_round is not None)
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
            timing = graph_timings(directory, selected_round=asynchronous_round or 1)
            receipt["four_token_graph_timings_ms"] = timing
            fields = ("prompt_ids", "output_ids", "counters", "draft_rounds")
            match = {field: waves[1][field] == waves[2][field] == waves[3][field] for field in fields}
            shift = waves[2]["decode_tps"] / median(waves[n]["decode_tps"] for n in (1, 3)) - 1
            receipt.update(exact=match, relative_decode_shift=shift)
            distinct_rank_markers = {graph["marker"] for graph in graphs} == {
                f"a12-target-device-{rank}-m4-c1" for rank in (0, 1)
            }
            receipt["admitted"] = (all(match.values()) and abs(shift) <= MAX_RELATIVE_DECODE_SHIFT
                                   and distinct_rank_markers and len(graphs) == 2)
            if asynchronous_round is not None:
                paths = sorted((directory / "control").glob("async-complete-device-*"))
                completed = [list(map(int, path.read_text().split())) for path in paths]
                marker_ok = ({path.name for path in paths} ==
                             {f"async-complete-device-{rank}" for rank in (0, 1)}
                             and len({values[0] for values in completed}) == 2
                             and all(values[1] == asynchronous_round <= values[2] <= asynchronous_round + 4
                                     for values in completed))
                controls = [timing["waves"][index]["selected_round"]["replay_ms"] for index in (1, 3)]
                target = timing["waves"][2]["selected_round"]["replay_ms"]
                local_shift = target / median(controls) - 1
                receipt["asynchronous_round"] = dict(
                    ordinal=asynchronous_round, markers_complete=marker_ok,
                    completed_after_round=[values[2] for values in completed],
                    replay_ms=target, control_replay_ms=controls, relative_replay_shift=local_shift,
                    round_admitted=marker_ok and abs(local_shift) <= MAX_RELATIVE_DECODE_SHIFT,
                )
                receipt["admitted"] = receipt["admitted"] and receipt["asynchronous_round"]["round_admitted"]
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



def assess_factorial(root, selected_round):
    fields = ("prompt_ids", "output_ids", "counters", "draft_rounds")
    arms = {}
    for lane in ("a1", "a2"):
        directory = root / lane
        wave_timing = graph_timings(directory, expected_groups=6, selected_round=selected_round)
        rows = {}
        for repeat in range(1, 6):
            row = load_wave(directory / f"2048-c1-r{repeat}.json")
            row["server_phases"] = server_phases(directory, repeat)
            row["draft_rounds"] = row["server_phases"]["draft_rounds"]
            row["graph_timing_ms"] = wave_timing["waves"][repeat]
            rows[repeat] = row
        treatments = {}
        for repeat, name in ((2, "sync"), (4, "trace")):
            control = (repeat - 1, repeat + 1)
            matches = {key: all(rows[index][key] == rows[repeat][key] for index in control)
                       for key in fields}
            shift = rows[repeat]["decode_tps"] / median(rows[index]["decode_tps"] for index in control) - 1
            marker_paths = sorted((directory / "control").glob(f"{name}-complete-device-*"))
            marked = [path.read_text().split() for path in marker_paths]
            if ({path.name for path in marker_paths} != {f"{name}-complete-device-{rank}" for rank in (0, 1)}
                    or {int(record[1]) for record in marked} != {selected_round}
                    or len({record[0] for record in marked}) != 2):
                raise ValueError(f"incomplete selected-round controls for {lane}/{name}")
            treatment = rows[repeat]["graph_timing_ms"]["selected_round"]
            controls = [rows[index]["graph_timing_ms"]["selected_round"] for index in control]
            treatments[name] = dict(
                repeat=repeat, exact_bracket=matches, relative_decode_shift=shift,
                request_admitted=all(matches.values()) and abs(shift) <= MAX_RELATIVE_DECODE_SHIFT,
                replay_ms=treatment["replay_ms"], control_replay_ms=[row["replay_ms"] for row in controls],
                delta_from_control_replay_ms=treatment["replay_ms"] - median(row["replay_ms"] for row in controls),
            )
        graphs = collect_targets(directory)
        if {g["marker"] for g in graphs} != {f"a12-target-device-{rank}-m4-c1" for rank in (0, 1)} or len(graphs) != 2:
            raise ValueError(f"missing selected-round graph trace on {lane}")
        code, oom = (directory / "container-exit.txt").read_text().split()
        arms[lane] = dict(waves=rows, treatments=treatments, graphs=graphs,
                          server_log_sha256=wave_timing["server_log_sha256"],
                          trailing_worker_only_records=wave_timing["trailing_worker_only_records"],
                          container_exit_code=int(code), container_oom_killed=oom == "true")
    return dict(run=root.name, selected_round=selected_round, arms=arms,
                max_relative_decode_shift=MAX_RELATIVE_DECODE_SHIFT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--factorial-round", type=int)
    mode.add_argument("--asynchronous-round", type=int)
    args = parser.parse_args()
    result = (assess_factorial(args.root, args.factorial_round) if args.factorial_round else
              assess(args.root, asynchronous_round=args.asynchronous_round))
    print(json.dumps(result, indent=2))

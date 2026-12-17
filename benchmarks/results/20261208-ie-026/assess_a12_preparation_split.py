"""Match segmented preparation timings to the historical native timers."""

import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import sys

from assess_a12_roctx_serving import graph_timings
from assess_stock_abba import load_wave
from assess_stock_decode_clocks import server_phases
from assess_stock_iteration_timing import decode_groups, GRAPH


PHASES = ("request_dispatch", "input_and_state", "attention_and_model_inputs", "pre_graph_tail")
INNER_PHASES = ("request_dispatch", "input_and_state", "attention_metadata", "embedding_inputs",
                "model_input_assembly", "pre_graph_tail")
TIMING = re.compile(r"Radiance preparation iteration\((\d+)\): gpu=([\d.,]+) ms host=([\d.,]+) ms")


ENGRAM_PHASES = ("hash_and_copy", "wait", "stage_rows")
ENGRAM_TIMING = re.compile(
    r"Radiance Engram host iteration\((\d+)\): hash_and_copy=([\d.]+) ms, "
    r"wait=([\d.]+) ms, stage_rows=([\d.]+) ms"
)


QUEUE_PHASES = ("previous_end", "iteration_start", "before_model_inputs")
QUEUE_TIMING = re.compile(
    r"Radiance Engram queue iteration\((\d+)\): previous_end=(-?\d+) "
    r"iteration_start=(-?\d+) before_model_inputs=(-?\d+)"
)


READER_TIMING = re.compile(
    r"Radiance Engram reader iteration\((\d+)\): calls=(\d+) rows=(\d+) logical_bytes=(\d+) "
    r"batch_total=([\d.]+) ms max_batch=([\d.]+) ms"
)


def assess(root, baseline, *, phases=PHASES, engram=False, queue=False, reader=False):
    arms = {}
    for lane in ("a1", "b1"):
        directory = root / lane
        path = directory / "server.log"
        if not path.is_file():
            continue
        timing = graph_timings(directory, expected_groups=3)
        log = path.read_text()
        groups = decode_groups(log)
        ordinary = {int(match[1]): float(match[2]) for match in GRAPH.finditer(log)}
        split = {}
        for match in TIMING.finditer(log):
            index = int(match[1])
            if index in split:
                raise ValueError(f"duplicate preparation record at {index}")
            gpu, host = [list(map(float, x.split(","))) for x in match.groups()[1:]]
            if len(gpu) != len(phases) or len(host) != len(phases) or abs(sum(gpu) - ordinary[index]) > 0.02:
                raise ValueError(f"preparation split does not reconcile at {index}")
            split[index] = dict(gpu=dict(zip(phases, gpu, strict=True)), host=dict(zip(phases, host, strict=True)))
        indices = {row["index"] for group in groups for row in group}
        if set(split) - indices - {max(indices) + 1} or indices - set(split):
            raise ValueError("incomplete or unscoped preparation records")
        engram_rows = {}
        if engram:
            for match in ENGRAM_TIMING.finditer(log):
                index = int(match[1])
                values = tuple(map(float, match.groups()[1:]))
                if (index in engram_rows or index not in split
                        or sum(values) > split[index]["host"]["model_input_assembly"] + 0.02):
                    raise ValueError(f"Engram timing escapes its model-input parent at {index}")
                engram_rows[index] = dict(zip(ENGRAM_PHASES, values, strict=True))
            if indices - set(engram_rows):
                raise ValueError("missing Engram timing from measured iterations")
        queue_rows = {}
        if queue:
            for match in QUEUE_TIMING.finditer(log):
                index = int(match[1])
                values = tuple(map(int, match.groups()[1:]))
                if index in queue_rows or index not in engram_rows or any(v not in (0, 1) for v in values):
                    raise ValueError(f"invalid readiness sample at {index}")
                queue_rows[index] = dict(zip(QUEUE_PHASES, values, strict=True))
            if indices - set(queue_rows):
                raise ValueError("missing stream readiness at logged Engram waits")
        reader_rows = {}
        if reader:
            for match in READER_TIMING.finditer(log):
                index, calls, rows, logical_bytes = map(int, match.groups()[:4])
                batch, longest = map(float, match.groups()[4:])
                if (index in reader_rows or index not in engram_rows or not 0 < calls <= rows <= logical_bytes
                        or not 0 <= longest <= batch <= engram_rows[index]["stage_rows"] + 0.02):
                    raise ValueError(f"reader timing escapes its staged host interval at {index}")
                reader_rows[index] = dict(calls=calls, rows=rows, logical_bytes=logical_bytes,
                                          batch_total_ms=batch, max_batch_ms=longest)
            if indices - set(reader_rows):
                raise ValueError("missing reader records on measured iterations")
        waves = []
        for index in (1, 2):
            name = f"2048-c1-r{index}.json"
            row = load_wave(directory / name)
            old = load_wave(baseline / lane / name)
            row["server_phases"] = server_phases(directory, index)
            baseline_phases = server_phases(baseline / lane, index)
            row["archive_match"] = {field: old[field] == row[field]
                                    for field in ("prompt_ids", "output_ids", "counters")}
            row["archive_match"]["draft_rounds"] = baseline_phases["draft_rounds"] == row["server_phases"]["draft_rounds"]
            row["archive_decode_tps"] = old["decode_tps"]
            row["archive_sha256"] = old["sha256"]
            row["timing_ms"] = timing["waves"][index]
            group = groups[index]
            row["preparation_split_ms"] = {}
            for clock in ("gpu", "host"):
                row["preparation_split_ms"][clock] = {}
                for phase in phases:
                    values = sorted(split[record["index"]][clock][phase] for record in group)
                    row["preparation_split_ms"][clock][phase] = dict(
                        median=median(values), p95=values[ceil(0.95 * len(values))-1], total=sum(values)
                    )
            if engram:
                row["engram_host_ms"] = {}
                for phase in ENGRAM_PHASES:
                    values = sorted(engram_rows[record["index"]][phase] for record in group)
                    row["engram_host_ms"][phase] = dict(
                        median=median(values), p95=values[ceil(0.95 * len(values))-1], total=sum(values)
                    )
            if queue:
                ready_stats = {}
                for phase in QUEUE_PHASES:
                    partitions = {
                        state: [engram_rows[item["index"]]["wait"] for item in group
                                if queue_rows[item["index"]][phase] == value]
                        for state, value in (("ready", 1), ("pending", 0))
                    }
                    ready_stats[phase] = {
                        state: dict(count=len(values), wait_total_ms=sum(values),
                                    wait_median_ms=median(values) if values else None)
                        for state, values in partitions.items()
                    }
                row["engram_queue_readiness"] = ready_stats
                row["longest_row_staging"] = [
                    dict(iteration=index, stage_rows_ms=engram_rows[index]["stage_rows"],
                         wait_ms=engram_rows[index]["wait"], readiness=queue_rows[index])
                    for index in sorted((item["index"] for item in group),
                                        key=lambda index: engram_rows[index]["stage_rows"], reverse=True)[:3]
                ]
            if reader:
                row["engram_direct_reader"] = {}
                for field in ("calls", "rows", "logical_bytes", "batch_total_ms", "max_batch_ms"):
                    values = sorted(reader_rows[item["index"]][field] for item in group)
                    row["engram_direct_reader"][field] = dict(
                        median=median(values), p95=values[ceil(0.95 * len(values))-1], total=sum(values)
                    )
                for tail in row["longest_row_staging"]:
                    tail["reader"] = reader_rows[tail["iteration"]]
                    tail["outside_reader_ms"] = tail["stage_rows_ms"] - tail["reader"]["batch_total_ms"]
            waves.append(row)
        arms[lane] = dict(server_log_sha256=timing["server_log_sha256"], waves=waves)
        if reader:
            backends = sorted(set(re.findall(r"PLE disk offload reads rows with O_DIRECT \(([^)]+)\)", log)))
            if not backends:
                raise ValueError("missing active direct reader identity")
            arms[lane]["active_direct_readers"] = backends
    pairs = []
    if len(arms) == 2:
        for stock, peer in zip(arms["a1"]["waves"], arms["b1"]["waves"], strict=True):
            fields = ("prompt_ids", "output_ids", "counters")
            exact = {key: stock[key] == peer[key] for key in fields}
            exact["draft_rounds"] = stock["server_phases"]["draft_rounds"] == peer["server_phases"]["draft_rounds"]
            delta = {clock: {phase: peer["preparation_split_ms"][clock][phase]["total"]
                             - stock["preparation_split_ms"][clock][phase]["total"] for phase in phases}
                     for clock in ("gpu", "host")}
            pair = dict(exact=exact, peer_minus_stock_total_ms=delta)
            if engram:
                pair["peer_minus_stock_engram_host_total_ms"] = {
                    phase: peer["engram_host_ms"][phase]["total"] - stock["engram_host_ms"][phase]["total"]
                    for phase in ENGRAM_PHASES
                }
            pairs.append(pair)
    return dict(run=root.name, baseline=baseline.name, arms=arms, pairs=pairs)


if __name__ == "__main__":
    flags = sys.argv[3:]
    if flags not in ([], ["--inner"], ["--engram"], ["--queue"], ["--reader"]):
        raise SystemExit("expected optional --inner, --engram, --queue or --reader")
    phases = INNER_PHASES if flags else PHASES
    print(json.dumps(assess(*map(Path, sys.argv[1:3]), phases=phases, engram=flags in (["--engram"], ["--queue"], ["--reader"]),
                          queue=flags in (["--queue"], ["--reader"]), reader=flags == ["--reader"]), indent=2))

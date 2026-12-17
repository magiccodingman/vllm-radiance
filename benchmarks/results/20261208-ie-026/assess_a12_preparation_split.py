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


def assess(root, baseline, *, phases=PHASES):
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
            waves.append(row)
        arms[lane] = dict(server_log_sha256=timing["server_log_sha256"], waves=waves)
    pairs = []
    if len(arms) == 2:
        for stock, peer in zip(arms["a1"]["waves"], arms["b1"]["waves"], strict=True):
            fields = ("prompt_ids", "output_ids", "counters")
            exact = {key: stock[key] == peer[key] for key in fields}
            exact["draft_rounds"] = stock["server_phases"]["draft_rounds"] == peer["server_phases"]["draft_rounds"]
            delta = {clock: {phase: peer["preparation_split_ms"][clock][phase]["total"]
                             - stock["preparation_split_ms"][clock][phase]["total"] for phase in phases}
                     for clock in ("gpu", "host")}
            pairs.append(dict(exact=exact, peer_minus_stock_total_ms=delta))
    return dict(run=root.name, baseline=baseline.name, arms=arms, pairs=pairs)


if __name__ == "__main__":
    phases = INNER_PHASES if sys.argv[3:] == ["--inner"] else PHASES
    print(json.dumps(assess(*map(Path, sys.argv[1:3]), phases=phases), indent=2))

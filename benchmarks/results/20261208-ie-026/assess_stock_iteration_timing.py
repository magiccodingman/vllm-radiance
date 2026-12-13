#!/usr/bin/env python3
"""Read native nonblocking iteration timings for the fixed Qwen4 2K/C1 panel."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from assess_stock_abba import load_wave
from assess_stock_decode_clocks import server_phases

ITERATION = re.compile(
    r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens, "
    r"iteration elapsed time: ([\d.]+) ms( \(dummy\))?,"
)

SPLIT = re.compile(
    r"Radiance split iteration\((\d+)\): target=([\d.]+) ms, "
    r"sample_and_draft=([\d.]+) ms, full=([\d.]+) ms"
)


def apply_splits(log, groups):
    parts = {}
    for match in SPLIT.finditer(log):
        index = int(match[1])
        target, sample_and_draft, full = map(float, match.groups()[1:])
        if index in parts or min(target, sample_and_draft) <= 0 or abs(target + sample_and_draft - full) > 0.02:
            raise ValueError(f"Invalid phase split for iteration {index}")
        parts[index] = (target, sample_and_draft, full)
    for group in groups:
        for row in group:
            target, sample_and_draft, full = parts.pop(row["index"])
            if abs(full - row["elapsed_ms"]) > 0.02:
                raise ValueError(f"Phase split disagrees with full timer at iteration {row['index']}")
            row.update(target_ms=target, sample_and_draft_ms=sample_and_draft)
    if parts:
        raise ValueError("Phase split records without matching worker iterations")


GRAPH = re.compile(
    r"Radiance graph iteration\((\d+)\): preparation=([\d.]+) ms, "
    r"replay=([\d.]+) ms, target_tail=([\d.]+) ms"
)
GRAPH_PHASES = ("preparation", "replay", "target_tail")


def apply_graph_splits(log, groups):
    parts = {}
    for match in GRAPH.finditer(log):
        index = int(match[1])
        times = tuple(map(float, match.groups()[1:]))
        if index in parts or min(times) < 0:
            raise ValueError(f"Invalid graph split for iteration {index}")
        parts[index] = times
    for group in groups:
        for row in group:
            times = parts.pop(row["index"])
            if abs(sum(times) - row["target_ms"]) > 0.02:
                raise ValueError(f"Graph split disagrees with target span at iteration {row['index']}")
            row.update({f"{phase}_ms": t for phase, t in zip(GRAPH_PHASES, times, strict=True)})
    if parts:
        raise ValueError("Graph split records without matching worker iterations")


def decode_groups(log):
    groups = []
    previous_index = -1
    for match in ITERATION.finditer(log):
        index, context, context_tokens, generation, generation_tokens = map(int, match.groups()[:5])
        elapsed = float(match[6])
        if index <= previous_index:
            raise ValueError("Worker iteration indices are out of order")
        previous_index = index
        if match[7]:
            continue
        if (context, context_tokens, generation, generation_tokens) == (1, 2048, 0, 0):
            groups.append([])
        elif (context, context_tokens, generation, generation_tokens) == (0, 0, 1, 4) and groups:
            groups[-1].append({"index": index, "elapsed_ms": elapsed})
        else:
            raise ValueError(f"Unexpected non-dummy worker geometry in {match[0]}")
    if len(groups) != 3 or any(not group for group in groups):
        raise ValueError("Missing 2K prefill delimiters or decode records")
    return groups


def assess(run, archive, *, split=False, graph_split=False):
    arms = {}
    for arm in ("a1", "a2"):
        directory = run / arm
        log = (directory / "server.log").read_bytes()
        groups = decode_groups(log.decode())
        if split or graph_split:
            apply_splits(log.decode(), groups)
        if graph_split:
            apply_graph_splits(log.decode(), groups)
        phases_to_summarize = (
            ("target", "sample_and_draft") if split or graph_split else ()
        ) + (GRAPH_PHASES if graph_split else ())
        rows = []
        for repeat in (1, 2):
            name = f"2048-c1-r{repeat}.json"
            row = load_wave(directory / name)
            reference = load_wave(archive / arm / name)
            fields = ("prompt_ids", "output_ids", "counters")
            row["archive_match"] = {field: row[field] == reference[field] for field in fields}
            row["archive_sha256"] = reference["sha256"]
            row["archive_decode_tps"] = reference["decode_tps"]
            phases = server_phases(directory, repeat)
            iterations = groups[repeat]
            rows.append({
                **row,
                "server_phases": phases,
                "observed_four_token_iterations": iterations,
                "median_iteration_ms": median(i["elapsed_ms"] for i in iterations),
                **({f"median_{phase}_ms": median(i[f"{phase}_ms"] for i in iterations)
                    for phase in phases_to_summarize}),
            })
        arms[arm] = {"server_log_sha256": hashlib.sha256(log).hexdigest(), "waves": rows}
    return {"run": run.name, "archive": archive.name, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--graph-split", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.archive, split=args.split, graph_split=args.graph_split), indent=2))


if __name__ == "__main__":
    main()

"""Attribute the sealed QSA operator's synchronous wall intervals."""

import argparse
import json
from pathlib import Path
from statistics import median

from assess_qsa_bundle_cost import compare, positive
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS
from qwen_r9700_lab.qsa_reference_bundle import LAYERS


def summarize(phases, *, joint):
    digest_names = ["input-input", "input-raw-q", "input-raw-k", "weight", "output-k"]
    required = {"lookup_ms", "projection_host_ms", "peer-k_ms", "key_receipt_ms", "total_ms"}
    if joint:
        digest_names.append("output-q")
        required.update(("peer-q_ms", "query_receipt_ms"))
    required.update(f"{name}_{part}_ms" for name in digest_names for part in ("host_snapshot", "hash"))
    if phases.keys() != required:
        raise ValueError("timing phases do not match the protected Q/K operation")
    positive(phases.values())
    result = {
        "input_hash": sum(phases[f"input-{name}_hash_ms"] for name in ("input", "raw-q", "raw-k")),
        "input_snapshot": sum(phases[f"input-{name}_host_snapshot_ms"] for name in ("input", "raw-q", "raw-k")),
        "weight_hash": phases["weight_hash_ms"],
        "weight_snapshot": phases["weight_host_snapshot_ms"],
        "lookup": phases["lookup_ms"],
        "projection_host": phases["projection_host_ms"],
        "output_wait_and_snapshot": sum(phases.get(f"output-{name}_host_snapshot_ms", 0) for name in ("q", "k")),
        "output_hash": sum(phases.get(f"output-{name}_hash_ms", 0) for name in ("q", "k")),
        "peer_copy_and_check": sum(phases.get(f"peer-{name}_ms", 0) for name in ("q", "k")),
        "receipt": phases["key_receipt_ms"] + phases.get("query_receipt_ms", 0),
        "total": phases["total_ms"],
    }
    if sum(v for k, v in result.items() if k != "total") > result["total"] + 0.05:
        raise ValueError("projection phase intervals overlap")
    return result


def assess(profiled, stock, frozen_stock, frozen_bundle):
    costs = compare(stock, profiled, frozen_stock, frozen_bundle)
    waves = rows(profiled, "held-width3.json")
    by_rank = []
    for rank in (0, 1):
        raw = rows(profiled, f"captures/qsa-bundle-breakdown-rank{rank}.jsonl")
        projections = rows(profiled, f"captures/qsa-piecewise-owned-key-rank{rank}.jsonl")
        if len(raw) != len(waves) * len(LAYERS) or len(projections) != len(raw):
            raise ValueError("missing timing or projection events")
        by_rank.append((raw, projections))
    collected = {placement: [] for placement in PLACEMENTS}
    for index, wave in enumerate(waves):
        placement = wave["label"]
        owner, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
        rank_sums = []
        for raw, protected in by_rank:
            batch = slice(index * len(LAYERS), (index + 1) * len(LAYERS))
            events, records = raw[batch], protected[batch]
            if any(item["owner"] != owner for item in (*events, *records)):
                raise ValueError("phase timings are not aligned with the repeated owner wave")
            if (tuple(item["layer"] for item in events) != LAYERS
                    or tuple(item["layer"] for item in records) != LAYERS):
                raise ValueError("timing scopes did not capture each owned layer exactly once")
            if any(a["packed"] != b["packed"] for a, b in zip(events, records, strict=True)):
                raise ValueError("exclusive measurement changed the projection geometry")
            per_layer = [summarize(event["phases"], joint=not record["raw_query_stock"])
                         for event, record in zip(events, records, strict=True)]
            rank_sums.append({key: sum(item[key] for item in per_layer) for key in per_layer[0]})
        if wave["repeat"] == 0:
            continue
        selected_rank = max(range(2), key=lambda rank: rank_sums[rank]["total"])
        collected[placement].append(dict(repeat=wave["repeat"], slower_host_rank=selected_rank,
                                         rank_phase_wall_ms=rank_sums))
    return {
        placement: dict(forward_and_wire=costs[placement]["metrics"],
                        median_phase_wall_ms={
                            phase: median(row["rank_phase_wall_ms"][row["slower_host_rank"]][phase]
                                          for row in waves_for_site)
                            for phase in waves_for_site[0]["rank_phase_wall_ms"][0]},
                        measured_waves=waves_for_site)
        for placement, waves_for_site in collected.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profiled", "stock", "frozen_stock", "frozen_bundle"):
        parser.add_argument(name, type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

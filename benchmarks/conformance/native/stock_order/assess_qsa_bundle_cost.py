"""Assess paired costs while preserving the separate stock and sealed numerical contracts."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS
from qwen_r9700_lab.qsa_reference_bundle import LAYERS
from seal_qsa_key_owner_panel import without_owner


def positive(values):
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("invalid timing measurement")


def panel(run, frozen, sealed):
    control = {wave["label"]: without_owner(wave["outputs"]) for wave in rows(frozen, "held-width3.json")}
    timings = [rows(run, f"captures/qsa-bundle-timing-rank{rank}.jsonl") for rank in (0, 1)]
    result = {}
    expected_layers = set(map(str, LAYERS))
    for wave, *events in zip(rows(run, "held-width3.json"), *timings, strict=True):
        label = wave["label"]
        key = wave["repeat"], label
        if key in result or without_owner(wave["outputs"]) != control[label]:
            raise ValueError(f"timed {label} wave changed its arm's protected wire")
        owner, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
        geometry = (2853, 0) if label == "later-peer" else (2846, 1422)
        for event in events:
            if (event["owner"], event["mode"], event["owned"], event["packed"], event["physical"]) != (
                    owner, "PIECEWISE", 1424, *geometry):
                raise ValueError("stock and bundle timing must use the exact rank-local prefill scope")
            operators = event["operators_ms"]
            expected_ops = {"stock-qk", "sealed-owned-projection"} if sealed else {"stock-qk"}
            if set(operators) != expected_ops or any(set(group) != expected_layers for group in operators.values()):
                raise ValueError("a rank omitted index projection measurements")
            positive([v for group in operators.values() for v in group.values()])
        forward = [event["forward_ms"] for event in events]
        positive([*forward, wave["wall_seconds"]])
        totals = [{name: sum(timings.values()) for name, timings in event["operators_ms"].items()}
                  for event in events]
        result[key] = dict(rank_forward_ms=forward, max_rank_forward_ms=max(forward),
                           wall_seconds=wave["wall_seconds"], rank_operator_totals_ms=totals,
                           rank_operator_ms=[ev["operators_ms"] for ev in events])
    if set(result) != {(repeat, label) for repeat in range(3) for label in PLACEMENTS}:
        raise ValueError("need a warmup and two measured repeats of every placement")
    return result, control


def compare(stock, sealed, stock_control, sealed_control):
    a, wa = panel(stock, stock_control, False)
    b, wb = panel(sealed, sealed_control, True)
    result = {}
    for label in PLACEMENTS:
        pairs = [dict(stock=a[r, label], sealed=b[r, label]) for r in (1, 2)]
        def midpoint(arm, field):
            return median(pair[arm][field] for pair in pairs)
        metrics = dict(
            forward_ms={arm: midpoint(arm, "max_rank_forward_ms") for arm in ("stock", "sealed")},
            forward_ratio=median(pair["sealed"]["max_rank_forward_ms"]/pair["stock"]["max_rank_forward_ms"] for pair in pairs),
            wall_seconds={arm: midpoint(arm, "wall_seconds") for arm in ("stock", "sealed")},
            wall_ratio=median(pair["sealed"]["wall_seconds"]/pair["stock"]["wall_seconds"] for pair in pairs),
            sealed_owned_operator_ms=median(max(rank["sealed-owned-projection"]
                                                for rank in pair["sealed"]["rank_operator_totals_ms"]) for pair in pairs),
            stock_qk_operator_ms=median(max(rank["stock-qk"]
                                           for rank in pair["stock"]["rank_operator_totals_ms"]) for pair in pairs),
        )
        result[label] = dict(identical_wire_across_arms=wa[label] == wb[label], pairs=pairs, metrics=metrics)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stock", "sealed", "stock_control", "sealed_control"):
        p.add_argument(key, type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))

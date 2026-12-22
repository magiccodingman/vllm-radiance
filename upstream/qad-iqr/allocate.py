"""Rank matched same-source IQR upgrades by development error saved per file byte."""

import argparse
import json
import math
from pathlib import Path


def select(gains, costs, budget, alpha=1.0, include_negative=False):
    if not 0 <= alpha <= 1 or budget < 0 or gains.keys() != costs.keys():
        raise ValueError("invalid budget or unmatched measurements")
    if any(not math.isfinite(g) or costs[k] <= 0 for k, g in gains.items()):
        raise ValueError("invalid error or upgrade cost")
    chosen = []
    for key in sorted(costs, key=lambda k: (-gains[k] / costs[k] ** alpha, k)):
        if costs[key] <= budget and (gains[key] > 0 or include_negative):
            chosen.append(key)
            budget -= costs[key]
    return chosen


def measure(low, high, plan, old, new):
    from compose import align

    costs, gains = {}, {}
    for key, entry in low.items.items():
        if not key.startswith("blk.") or entry[14] < 4 or "attn_output" in key:
            continue
        i = int(key.split(".")[1])
        if high.items[key][4:14] != entry[4:14]:
            raise ValueError(key)
        pieces = plan[key]["pieces"]
        if sum(p["shape"][0] for p in pieces) != entry[5]:
            raise ValueError("invalid fused shape " + key)

        def error(report):
            layer = report["layers"][i]
            if layer["layer"] != i:
                raise ValueError("layer order")
            e = layer["isolated_projection_l2"]
            return sum(
                e[p["tensor"].split(f"layers.{i}.")[1][:-7]] ** 2
                * p["shape"][0]
                / entry[5]
                for p in pieces
            )

        gains[key] = error(old) - error(new)
        costs[key] = align(high.items[key][17]) - align(entry[17])
    if len(costs) != 312:
        raise ValueError("unexpected Muse projection inventory")
    return gains, costs


if __name__ == "__main__":
    from compose import Rad

    p = argparse.ArgumentParser()
    for name in ("base", "high", "plan", "low_replay", "high_replay", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--limit",
        type=int,
        required=True,
        help="total model bytes including file padding",
    )
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument(
        "--include-negative", action="store_true", help="build the full high control"
    )
    a = p.parse_args()
    lo, hi = Rad(a.base), Rad(a.high)
    plans = {r["name"]: r for r in map(json.loads, a.plan.read_text().splitlines())}
    old, new = [json.loads(x.read_text()) for x in (a.low_replay, a.high_replay)]
    if old["kind"] != new["kind"] or any(r["phase"] != "complete" for r in (old, new)):
        raise ValueError("source or replay mismatch")
    gains, costs = measure(lo, hi, plans, old, new)
    chosen = select(gains, costs, a.limit - lo.h[1], a.alpha, a.include_negative)
    size = lo.h[1] + sum(costs[k] for k in chosen)
    result = dict(
        weights=chosen,
        bytes=size,
        limit=a.limit,
        alpha=a.alpha,
        source=old["kind"],
        estimated_squared_error_gain=gains,
        costs=costs,
    )
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(len(chosen), size, size / 2**30)

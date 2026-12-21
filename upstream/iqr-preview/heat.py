"""Replay synthetic IQ5R TP1 graph routes to size a frozen cold tier."""

import argparse
import json
from pathlib import Path

import numpy as np

STRIDE = 1311232 + 655872
TRAIN = ("coding-c1", "coding-c2", "coding-c4", "coding-c8")
TEST = ("coding", "review", "held")
BUDGETS = (1024, 2048, 3072, 4096, 6144)


def activity(path):
    with np.load(path) as a:
        ids, widths, prefill = a["ids"], a["widths"], a["prefill"]
    n = len(widths)
    assert ids.shape == (40, n, 256) and prefill.shape == (40, 256)
    hits = np.zeros((n, 40, 256), dtype=bool)
    for i, w in enumerate(widths):
        hits[i, np.arange(40)[:, None], ids[:, i, :w]] = True
    return hits.reshape(n, -1), prefill.flatten()


def rank(training, excluded):
    # Equal task weight, each distinct expert read counts once per step.
    scores = sum(x.mean(axis=0) for x, _ in training)
    pref = sum(p.astype(float) for _, p in training)
    scores += 0.25 * pref / max(1, pref.mean() * 32)
    scores[excluded] = np.inf
    return np.argsort(scores, kind="stable")[: len(scores) - len(excluded)]


def simulate(x, order, budget, moves):
    allowed = np.zeros(x.shape[1], bool)
    allowed[order] = True
    cold = np.zeros_like(allowed)
    cold[order[:budget]] = True
    heat = np.zeros(len(cold))
    misses, swaps = [], 0
    for row in x:
        misses.append(np.count_nonzero(row & cold))
        if moves:
            heat *= 0.97
            heat += row
            promote = np.flatnonzero(row & cold)
            if not len(promote):
                continue
            evict = np.flatnonzero(allowed & ~cold)
            n = min(moves, len(promote), len(evict))
            hi = promote[np.argsort(-heat[promote])[:n]]
            lo = evict[np.argpartition(heat[evict], n - 1)[:n]]
            lo = lo[np.argsort(heat[lo])]
            choose = heat[hi] > heat[lo] + 1
            cold[lo[choose]] = True
            cold[hi[choose]] = False
            swaps += int(choose.sum())
    return {
        "mean_cold": round(float(np.mean(misses)), 2),
        "p95_cold": int(np.percentile(misses, 95)),
        "promotions": swaps,
        "logical_mib_step": round((sum(misses) + swaps) * STRIDE / 2**20 / len(x), 2),
    }


def main():
    import ast

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protected = {}
    for line in (args.root / "trace.log").read_text().splitlines():
        if line.startswith("IQKEEP "):
            _, layer, keep = line.split(" ", 2)
            protected[int(layer)] = ast.literal_eval(keep)
    assert set(protected) == set(range(40))
    excluded = [i * 256 + j for i, ids in protected.items() for j in ids]
    data = {
        name: activity(args.root / "trace" / (name + ".npz")) for name in TRAIN + TEST
    }
    order = rank([data[t] for t in TRAIN], excluded)
    plan = {"training": TRAIN, "protected": protected, "cold_first": order.tolist()}
    (args.output / "plan.json").write_text(json.dumps(plan) + "\n")
    for name, (x, p) in data.items():
        result = {
            "wave": name,
            "steps": len(x),
            "mean_active": round(float(x.sum(axis=1).mean()), 2),
            "prefill_distinct": int(np.count_nonzero(p)),
            "tiers": {},
        }
        for budget in BUDGETS:
            result["tiers"][budget] = {
                moves: simulate(x, order, budget, moves)
                for moves in ((0, 8, 32) if name in TEST else (0,))
            }
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

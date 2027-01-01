"""Summarize paired score arrays, retaining source slices and influence."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(docs, base, trial):
    if (
        base.shape != trial.shape
        or base.ndim != 2
        or base.shape[1] != 5
        or not np.isfinite([base, trial]).all()
        or not np.array_equal(base[:, 2:4], trial[:, 2:4])
    ):
        raise ValueError("teacher, shape or score drift")

    def stats(x):
        k = x[:, 0]
        return {
            "n": len(k),
            "mean": float(k.mean()),
            "median": float(np.median(k)),
            "p95": float(np.quantile(k, 0.95)),
            "p99": float(np.quantile(k, 0.99)),
            "max": float(k.max()),
            "worst_1pct": float(np.sort(k)[-max(1, len(k) // 100) :].mean()),
            "flips_gt1": int(((x[:, 2] > 1) & (x[:, 1] == 0)).sum()),
            "top1": float(x[:, 1].mean()),
            "ppl": float(np.exp(-x[:, 4].mean())),
        }

    groups = {}
    sums = []
    ends = []
    start = 0
    for i, doc in enumerate(docs):
        n = doc["tokens"] - doc["score_from"] - 1
        if doc["row0"] != start or n <= 0:
            raise ValueError("offset")
        groups.setdefault(doc["source"].split("/")[0], []).append(i)
        sums.append(
            [x[start : start + n, 0].sum(dtype=np.float64) for x in (base, trial)]
        )
        start += n
        ends.append(start)
    if start != len(base) or len(docs) < 2:
        raise ValueError("incomplete")
    a, b = np.array(sums).T
    rng = np.random.default_rng(214)
    ix = np.concatenate(
        [rng.choice(g, (10000, len(g))) for g in groups.values()], axis=1
    )
    bootstrap = 100 * (1 - b[ix].sum(1) / a[ix].sum(1))
    loo = 100 * (1 - (b.sum() - b) / (a.sum() - a))
    if not np.isfinite(bootstrap).all() or not np.isfinite(loo).all():
        raise ValueError("undefined ratio")
    slices = {}
    for key, g in groups.items():
        pieces = [slice(docs[i]["row0"], ends[i]) for i in g]
        slices[key] = [
            stats(np.concatenate([x[s] for s in pieces])) for x in (base, trial)
        ]

    def row(j):
        i = int(np.searchsorted(ends, j, side="right"))
        return {
            "source": docs[i]["source"],
            "document": i,
            "offset": int(j - docs[i]["row0"]),
            "control": float(base[j, 0]),
            "candidate": float(trial[j, 0]),
        }

    diff = trial[:, 0] - base[:, 0]
    return {
        "control": stats(base),
        "candidate": stats(trial),
        "gain_pct": float(100 * (1 - b.sum() / a.sum())),
        "improved": int((b < a).sum()),
        "documents": len(a),
        "document_ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "leave_one_out_range": [float(loo.min()), float(loo.max())],
        "slices": slices,
        "largest_increases": [row(j) for j in np.argsort(diff)[-5:][::-1]],
        "worst_candidate": [row(j) for j in np.argsort(trial[:, 0])[-5:][::-1]],
    }


if __name__ == "__main__":
    from score import panel

    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("directory", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    docs, _, raw = panel(args.panel)
    import hashlib

    records = []
    for label in ("control", args.name):
        prefix = args.directory / f"{args.panel}-{label}"
        rec = json.loads(prefix.with_suffix(".json").read_text())
        if (
            rec["panel"] != args.panel
            or rec["name"] != label
            or rec["token_sha"]
            != hashlib.sha256(np.asarray(raw, dtype="<i4").tobytes()).hexdigest()
        ):
            raise ValueError("panel")
        records.append(np.load(prefix.with_suffix(".npy"), allow_pickle=False))
    print(json.dumps(analyze(docs, *records), indent=2, allow_nan=False))

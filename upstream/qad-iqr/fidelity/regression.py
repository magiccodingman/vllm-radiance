"""Compare Muse historical full-panel replays with paired document resampling."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(control, trial, docs, seed=214):
    if (
        control.shape != trial.shape
        or trial.shape != (65536, 5)
        or not np.array_equal(control[:, 2:4], trial[:, 2:4])
    ):
        raise ValueError("teacher or extent mismatch")
    if not np.isfinite([control, trial]).all():
        raise ValueError("invalid values")
    sums = []
    pos = 0
    for d in docs:
        count = d["tokens"] - 1 - d["score_from"]
        if d["row0"] != pos or count <= 0:
            raise ValueError("invalid record")
        sums.append([x[pos : pos + count, 0].sum() for x in (control, trial)])
        pos += count
    if pos != len(trial):
        raise ValueError("incomplete records")
    a, b = np.array(sums).T
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(10000, len(a)))
    gains = 100 * (1 - b[idx].sum(axis=1) / a[idx].sum(axis=1))
    tail = np.argsort(control[:, 0])[-655:]

    def metrics(x):
        return {
            "mean": float(x[:, 0].mean()),
            "p99": float(np.quantile(x[:, 0], 0.99)),
            "top1": float(x[:, 1].mean()),
            "flips_gt1": int(((x[:, 1] == 0) & (x[:, 2] > 1)).sum()),
            "ppl": float(np.exp(-x[:, 4].mean())),
            "original_tail_sum": float(x[tail, 0].sum()),
        }

    return {
        "baseline": metrics(control),
        "candidate": metrics(trial),
        "reduction_pct": float(100 * (1 - b.sum() / a.sum())),
        "document_interval_pct": np.quantile(gains, [0.025, 0.975]).tolist(),
        "improved": int((a > b).sum()),
        "documents": len(a),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    from score import panel

    docs, _, raw = panel("heldout")
    refs = [
        json.loads(p.with_suffix(".json").read_text())
        for p in (args.baseline, args.candidate)
    ]
    if (
        hashlib.sha256(np.asarray(raw, dtype="<i4").tobytes()).hexdigest()
        != refs[0]["token_sha"]
    ):
        raise ValueError("input drift")
    if refs[0]["token_sha"] != refs[1]["token_sha"] or any(
        r["panel"] != "heldout" for r in refs
    ):
        raise ValueError("panel mismatch")

    def read(prefix, key):
        return np.load(str(prefix) + "-" + key + ".npy", allow_pickle=False)

    if not np.array_equal(
        read(args.baseline, "0_to_1"), read(args.candidate, "0_to_1")
    ):
        raise ValueError("teacher control drift")
    print(
        json.dumps(
            {
                name: compare(read(args.baseline, k), read(args.candidate, k), docs)
                for name, k in [("INT4", "1_to_2"), ("BF16", "0_to_2")]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

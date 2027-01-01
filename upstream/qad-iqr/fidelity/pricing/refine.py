"""Propose exchanges from screen KL. Hold confirmation and final panels apart."""

import json
from pathlib import Path

import numpy as np


def fit(rows, budget=0.5):
    """Regularized minimum-norm credit assignment on observed swap sets."""
    keys = sorted(set().union(*(keys for keys, _ in rows)))
    if not keys or not 0 < budget <= 1:
        raise ValueError("empty or invalid design")
    x = np.array([[float(k in selected) for k in keys] for selected, _ in rows])
    y = np.array([gain for _, gain in rows])
    if not np.isfinite(y).all():
        raise ValueError("nonfinite KL gain")
    scale = np.linalg.norm(x, axis=1)
    if (scale == 0).any():
        raise ValueError("empty allocation")
    # Unit-length rows prevent a large map dominating by cardinality.
    z = x / scale[:, None]
    weights = z.T @ np.linalg.solve(z @ z.T + np.eye(len(rows)), y / scale)
    penalty = budget * np.median(np.abs(weights))
    return dict(zip(keys, (weights - penalty).tolist(), strict=True))


def screen(tier, base, donors, root=Path("evaluation"), models=Path("/models")):
    seen = set()
    rows = []
    for group in ("block-protectq-delayed-joint", "tail-relative-guarded"):
        folder = root / ("transfer-group-" + group)
        directory = folder / tier / "screen"
        if not directory.exists():
            continue

        def load(p):
            return json.loads(p.read_text())

        ref = load(directory / "screen-control.json")
        for path in sorted(directory.glob("screen-*.json")):
            trial = load(path)
            if trial["name"] == "control" or trial["identity"] in seen:
                continue
            meta = load(models / f"{tier}-{trial['name']}.json")
            if not (
                ref["identity"] == trial["base"] == base
                and ref["token_sha"] == trial["token_sha"]
                and ref["panel"] == trial["panel"] == "screen"
                and trial["identity"] == meta["sha256"]
                and all(meta["weights"][k][0] == donors[k] for k in meta["changed"])
            ):
                raise ValueError(path)
            seen.add(trial["identity"])
            gain = 1 - trial["metrics"]["mean"] / ref["metrics"]["mean"]
            rows.append((set(meta["changed"]), gain))
    if len(rows) < 3:
        raise ValueError("insufficient independent maps")
    return fit(rows)

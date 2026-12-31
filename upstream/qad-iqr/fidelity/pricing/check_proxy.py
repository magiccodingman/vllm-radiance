"""Compare whole-block exchange predictions against earlier IQ3R development trials."""

import json
from pathlib import Path

import numpy as np

from pricing.prices import HIGH, KV, scores, selection


def rank(x):
    a = np.asarray(x)
    return (a[:, None] > a).sum(1) + 0.5 * (a[:, None] == a).sum(1)


def stats(x, y):
    return {
        "count": len(x),
        "sign_matches": int(np.sum(np.sign(x) == np.sign(y))),
        "spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]),
    }


def audit(panel, prices):
    root = Path("evaluation")
    control = json.loads((root / f"{panel}-control.json").read_text())
    rows = {}
    gains = scores()
    labels = [
        "k48",
        "v48",
        "query",
        "gate4",
        "down4",
        "random4",
        "keys16",
        "keys32",
        "keys48",
        "joint4",
        "joint8",
        "joint8+gate4",
        "kv96",
    ]
    for name in labels:
        path = root / f"{panel}-{name}.json"
        if not path.exists():
            continue
        source = json.loads(path.read_text())
        assert all(source[k] == control[k] for k in ("token_sha", "base", "panel"))
        patch = selection(name)
        assert all(prices[k][0] == v for k, v in patch.items())
        pred = np.array([prices[k][1] for k in patch]).sum(0)
        rows[name] = {
            "gain": control["metrics"]["mean"] - source["metrics"]["mean"],
            "block": float(pred.mean()),
            "positive_rows": int((pred > 0).sum()),
        }
        if KV not in patch.values():
            rows[name]["old"] = sum(
                (1 if v == HIGH else -1) * gains[k] for k, v in patch.items()
            )
    out = {"cases": rows}
    for metric in ("block", "old"):
        pairs = [(r[metric], r["gain"]) for r in rows.values() if metric in r]
        if len(pairs) > 2:
            out[metric] = stats(*zip(*pairs, strict=True))
    return out


if __name__ == "__main__":
    data = json.loads(Path("evaluation/layer-prices.json").read_text())
    print(
        json.dumps(
            {k: audit(k, data["prices"]) for k in ("screen", "confirm")},
            indent=2,
            allow_nan=False,
        )
    )

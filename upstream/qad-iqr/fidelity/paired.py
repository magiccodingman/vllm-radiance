"""Compare matched score records with paired resampling of whole documents."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired(root, panel, name):
    def read(label):
        prefix = root / f"{panel}-{label}"
        scores = np.load(str(prefix) + ".npy", allow_pickle=False)
        report = json.loads(Path(str(prefix) + ".json").read_text())
        if (
            report["name"] != label
            or report["panel"] != panel
            or scores.shape != (report["metrics"]["n"], 5)
            or not np.isfinite(scores).all()
            or not np.isclose(scores[:, 0].mean(), report["metrics"]["mean"], rtol=1e-9)
        ):
            raise ValueError(label)
        return report, scores

    a, x = read("control")
    b, y = read(name)
    if any(a[k] != b[k] for k in ("token_sha", "base")) or not np.array_equal(
        x[:, 2:4], y[:, 2:4]
    ):
        raise ValueError("teacher or panel drift")
    docs = [
        json.loads(line)
        for line in (root / panel / "kld.jsonl").read_text().splitlines()
    ]
    if len(x) != 512 * len(docs):
        raise ValueError("expected fixed 512-position records")
    categories = {}
    for i, d in enumerate(docs):
        categories.setdefault(d["source"].split("/")[0], []).append(i)
    rng = np.random.default_rng(214)
    idx = np.concatenate(
        [rng.choice(v, (10000, len(v))) for v in categories.values()], axis=1
    )
    control = x[:, 0].reshape(-1, 512).mean(1)
    trial = y[:, 0].reshape(-1, 512).mean(1)
    gains = 100 * (1 - trial[idx].mean(1) / control[idx].mean(1))
    return {
        "relative_reduction_pct": 100 * (1 - trial.mean() / control.mean()),
        "document_interval_pct": np.percentile(gains, [2.5, 97.5]).tolist(),
        "improved_documents": int((trial < control).sum()),
        "documents": len(docs),
        "category_delta_nats": {
            k: float((trial[v] - control[v]).mean()) for k, v in categories.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("screen", "confirm", "fresh"))
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            {k: paired(Path("evaluation"), args.panel, k) for k in args.names}, indent=2
        )
    )

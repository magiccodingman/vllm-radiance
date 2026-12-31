"""Pair stored Radiance dense recordings with exact top entries."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def load(root):
    meta = json.loads((root / "kld.json").read_text())
    identity = (
        meta["docs"],
        meta["n_vocab"],
        meta["rows"],
        hashlib.sha256((root / "tokens.i32").read_bytes()).hexdigest(),
    )
    l = np.memmap(
        root / "logp.f16", mode="r", dtype="<f2", shape=(meta["rows"], meta["n_vocab"])
    )
    top = np.fromfile(root / "top.bin", dtype=[("id", "<i4"), ("lp", "<f4")]).reshape(
        meta["rows"], meta["top"]
    )

    def rows(sl):
        x = l[sl].astype("float64")
        np.put_along_axis(x, top[sl]["id"], top[sl]["lp"], axis=1)
        x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
        return x

    return identity, rows


recordings = {tag: load(Path("data/" + tag + ".kl")) for tag in sys.argv[1:]}
identity = next(iter(recordings.values()))[0]
assert all(idn == identity for idn, _ in recordings.values())
rows = []
for i in range(0, identity[2], 8):
    data = {k: read(slice(i, i + 8)) for k, (_, read) in recordings.items()}
    for a, b in itertools.permutations(data, 2):
        p, q = data[a], data[b]
        with np.errstate(invalid="ignore"):
            d = np.sum(np.exp(p) * np.where(np.isfinite(p), p - q, 0.0), axis=1)
        assert np.all(np.isfinite(d)) and np.min(d) >= -1e-10
        for j, x in enumerate(d):
            doc = next(d for d in reversed(identity[0]) if i + j >= d["row0"])
            rows.append(
                {
                    "ref": a,
                    "test": b,
                    "source": doc["source"],
                    "position": doc["score_from"] + i + j - doc["row0"],
                    "kl": float(x),
                    "match": bool(p[j].argmax() == q[j].argmax()),
                }
            )
print(
    json.dumps(
        {"docs": identity[0], "vocab": identity[1], "hash": identity[3], "rows": rows}
    )
)

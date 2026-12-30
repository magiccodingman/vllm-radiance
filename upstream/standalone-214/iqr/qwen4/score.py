import json
from pathlib import Path

import numpy as np

from prepare import kinds

if not __debug__:
    raise RuntimeError("This screen requires assertions")


def gram(l, p, k):
    return sum(
        np.fromfile(f"cal/gram.r{r}.blk.{l}.ffn_{p}_exps.bin", "<f4", offset=32)
        .reshape(k, k)
        .astype("d")
        for r in (0, 1)
    )


def rel(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def matrix(f, k):
    w = np.fromfile(f, "<f4").reshape(-1, k)
    assert w.shape == (1024 if k == 2048 else 2048, k) and np.isfinite(w).all()
    return w


def expert(x, a, b):
    g, u = np.split(x @ a.T, 2, axis=-1)
    return ((g / (1 + np.exp(-np.clip(g, -60, 60)))) * u) @ b.T


def grade(l, e):
    G = gram(l, "gate_up", 2048)
    D = gram(l, "down", 512)
    rng = np.random.default_rng(l * 256 + e)
    x = (
        rng.standard_normal((384, 2048))
        @ np.linalg.cholesky(G / (2 * 4450416) + np.eye(2048) * 1e-9).T
    ).astype("f")
    bf = [
        matrix(f"inputs/{l}-{e}-bf-{p}", k)
        for p, k in [("gate_up", 2048), ("down", 512)]
    ]
    ref = expert(x, *bf)
    results = []
    for kind in kinds:
        tag = f"{l}-{e}-{kind}"
        a, b = [
            matrix(f"inputs/{tag}-{p}", k)
            for p, k in [("gate_up", 2048), ("down", 512)]
        ]
        src = expert(x, a, b)

        def weighted(w, t, h):
            delta = w - t
            return float(np.sqrt(np.sum((delta @ h) * delta) / np.sum((t @ h) * t)))

        def options(p, k, t, base, h, tag=tag):
            for f in sorted(Path("decoded").glob(f"{tag}-{p}-*")):
                w = matrix(f, k)
                yield (
                    f.name[len(tag) + len(p) + 2 :],
                    (w, weighted(w, t, h), weighted(w, base, h)),
                )

        gates = dict(options("gate_up", 2048, a, bf[0], G))
        downs = dict(options("down", 512, b, bf[1], D))
        assert len(gates) == 4 and len(downs) == 2
        for gt, (ga, ge, gb) in gates.items():
            for dt, (db, de, bd) in downs.items():
                pred = expert(x, ga, db)
                results.append(
                    {
                        "layer": l,
                        "expert": e,
                        "kind": kind,
                        "gate": gt,
                        "down": dt,
                        "gate_rel": ge,
                        "down_rel": de,
                        "gate_bf": gb,
                        "down_bf": bd,
                        "source_bf": rel(src, ref),
                        "extra": rel(pred, src),
                        "total": rel(pred, ref),
                    }
                )
    print(l, e, flush=True)
    return results


if __name__ == "__main__":
    out = []
    for l, e in sorted(
        {
            tuple(map(int, p.name.split("-")[:2]))
            for p in Path("inputs").glob("*-bf-down")
        }
    ):
        out += grade(l, e)
    assert len(out) == 288
    Path("scores.json").write_text(json.dumps(out, indent=2, allow_nan=False))

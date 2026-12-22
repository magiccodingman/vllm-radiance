"""Measure recoverable source-grid residuals without touching the evaluation panels."""

import argparse
import json
import re
from pathlib import Path
import numpy as np
from compose import Rad
from grids import Source, decode as unpack


def bf(a):
    return (a.astype("u4") << 16).view("f4")


def decode(path, segments, plan, take):
    r, c = plan["shape"]
    b = int(re.search("codes=u([45])", plan["stored"])[1])
    step = int(re.search("tcq_rows=([0-9]+)", plan["stored"])[1])

    def read(i, typ, shape):
        off, size = segments[i]
        assert size == np.dtype(typ).itemsize * np.prod(shape)
        return np.memmap(path, mode="r", offset=off, dtype=typ, shape=shape)

    pack = read(0, "u1", (r, c * b // 8))
    lut = read(2, "i1", (65536,))
    starts = take // step * step
    span = np.minimum(r - starts, step)
    j = np.arange(c) * b
    state = np.zeros((len(take), c), dtype=np.uint32)
    for d in (3, 2, 1, 0):
        x = pack[starts + (take - starts - d) % span].astype("u2")
        a = x[:, j // 8]
        z = x[:, np.minimum(j // 8 + 1, x.shape[1] - 1)]
        codes = ((a + (z << 8)) >> (j % 8)) & ((1 << b) - 1)
        state = ((state << b) | codes.astype("u4")) & 65535
    if len(segments) == 5:
        scales = read(1, "<f4", (r, 1))[take] * read(4, "<f4", (1, c // 128))
    else:
        scales = bf(read(1, "<u2", (r, c // 128))[take])
    w = (lut[state].reshape(len(take), -1, 128) * scales[:, :, None]).reshape(-1, 128)
    for h in range(7):
        x = w.reshape(-1, 2, 1 << h)
        a, b = x[:, 0].copy(), x[:, 1].copy()
        x[:, 0] = a + b
        x[:, 1] = a - b
    return w.reshape(len(take), c)


def screen(source, model, plan):
    rng = np.random.default_rng(511)
    rad = Rad(model)
    src = Source(source)
    for key, p in sorted(plan.items()):
        if not key.startswith("blk.") or p["stored"] == "as is":
            continue
        if int(key.split(".")[1]) not in (
            0,
            1,
            4,
            9,
            14,
            19,
            24,
            29,
            34,
            39,
            44,
            49,
            51,
        ):
            continue
        entry = rad.items[key]
        parts = [rad.plane(entry[15] + j) for j in range(entry[14])]
        rows, cols = p["shape"]
        take = np.sort(rng.choice(rows, 24, replace=False))
        ref = []
        at = 0
        for x in p["pieces"]:
            n = x["shape"][0]
            ix = take[(take >= at) & (take < at + n)] - at
            if len(ix):
                kind, arr = src.planes(x["tensor"], n, cols)
                ref.append(
                    bf(unpack(kind, *(a[ix] if a.ndim == 2 else a for a in arr)))
                )
            at += n
        assert at == rows
        target = np.concatenate(ref).astype("f8")
        actual = decode(model, parts, p, take).astype("f8")
        energy = float(np.square(target - actual).sum())
        result = dict(
            name=key, l2=(energy / np.square(target).sum()) ** 0.5, rows=take.tolist()
        )
        for group in (16, 128, 256):
            u, v = (x.reshape(-1, group) for x in (target, actual))
            ratio = np.sum(u * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1.0e-25)
            result["gain" + str(group)] = (
                1 - float(np.square(u - v * ratio[:, None]).sum()) / energy
            )
            result["dc" + str(group)] = (
                float(np.square(np.mean(u - v, axis=1)).sum()) * group / energy
            )
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["source", "donor", "plan", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    plan = {r["name"]: r for r in map(json.loads, a.plan.read_text().splitlines())}
    rows = list(screen(a.source, a.donor, plan))
    assert len(rows) == 91
    with a.out.open("x") as f:
        json.dump(rows, f, indent=2)

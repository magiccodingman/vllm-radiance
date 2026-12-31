"""CPU checks of fixed-code refitting and actual IQ3R attention readback."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np
from compose import Rad
from fit import ROOT, decode, install, ratio_numpy


class Sample:
    def __init__(self, path):
        self.obj = Rad(path)
        self.data = np.memmap(path, dtype="u1", mode="c")
        self.native = ct.CDLL(str(ROOT / "scratch/decode.so")).decoded
        self.native.argtypes = [
            ct.c_void_p,
            ct.c_long,
            ct.c_long,
            ct.POINTER(ct.c_void_p),
            ct.c_long,
            ct.c_long,
            ct.c_void_p,
        ]
        self.plan = {
            d["name"]: d
            for d in map(
                json.loads,
                (ROOT / "manifests/INT4-donor3-plan.jsonl").read_text().splitlines(),
            )
        }
        self.sha = "test"

    def arrays(self, key):
        item = self.obj.items[key]
        pairs = [self.obj.plane(i) for i in range(item[15], item[15] + item[14])]
        return [self.data[p : p + s] for p, s in pairs]


def run():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(9, 25))
    x = rng.normal(size=(29, 25))
    w = q + rng.normal(size=q.shape) * 0.1
    actual = ratio_numpy(q, w, x.T @ x)
    expected = ((q @ x.T) * (w @ x.T)).sum(1) / ((q @ x.T) ** 2).sum(1)
    np.testing.assert_allclose(actual, expected)
    assert (ratio_numpy(q, w, np.zeros((25, 25))) == 1).all()
    src = Path("/old/IQ3R-plus.rad")
    model = Sample(src)
    name = "blk.0.attn_k.weight"
    q = decode(model, name, 0, 256)
    scales = model.arrays(name)[1].view("<f4").copy()
    restore = install(model, {"__sha256__": np.array("test"), name: scales * 2})
    np.testing.assert_array_equal(2 * q, decode(model, name, 0, 256))
    restore()
    np.testing.assert_array_equal(q, decode(model, name, 0, 256))
    assert np.isfinite(q).all() and q.std() > 0
    print("OK", q.std())


if __name__ == "__main__":
    run()

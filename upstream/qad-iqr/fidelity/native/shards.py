"""Offline native libquant TP2 cut witnesses. This does not observe device kernels."""

import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from candidate import Candidate
from fast_decode import FORMATS

# Native TP readback only. Never enable the Triton fast path for two bits.
SHARD_FORMATS = {
    **FORMATS,
    "71d5ee6ae64a1307cf886b405feea34398d934ee483dc11aa737935b9db2630a": (5, 256),
    "ba5b93cdf37c9609b46c1fe84cb9f313eecfc3b7ec2cc10b7e8034341d0b0e07": (2, 512),
    "24218ddc4b762067d7946ef8f28b301f4827f9c85e02c3b3eff720c33d6da822": (2, 256),
}


def span(lo, hi):
    if not (0 <= lo < hi <= 19968 and lo % 512 == 0 and hi % 512 == 0):
        raise ValueError("partial trellis")
    return hi - lo


def decode(c, desc, r, k, arrays, first, n):
    ptrs = (ctypes.c_void_p * 5)(*(a.ctypes.data for a in arrays))
    assert all(x.flags.c_contiguous for x in arrays)
    data = np.empty((n, k), dtype=np.float32)
    assert (
        c.native(desc, r, k, ptrs, first, n, data.ctypes.data) == 0
        and np.isfinite(data).all()
    )
    return data


def compare(c, key, lo, hi):
    r, k = c.plan[key]["shape"]
    desc = c.obj.enc(c.obj.items[key])
    bits, run = SHARD_FORMATS[hashlib.sha256(desc).hexdigest()]
    p, rs, lut, mad, cs = arr = c.arrays(key)
    lut_bytes = 32768 if bits == 2 else 65536
    assert [a.size for a in arr] == [r * k * bits // 8, r * 4, lut_bytes, 8, k // 32]
    packed = p.reshape(r, k * bits // 8)
    m = span(lo, hi)
    if "gate_up" in key:
        assert run == 512 and (r, k) == (39936, 6656)
        rows = np.r_[lo:hi, 19968 + lo : 19968 + hi]
        local = [packed[rows], rs.reshape(r, 4)[rows], lut, mad, cs]
        checks = []
        for part in (0, 1):
            for offset in (0, m - run):
                a = decode(c, desc, r, k, arr, part * 19968 + lo + offset, run)
                b = decode(c, desc, 2 * m, k, local, part * m + offset, run)
                checks.append((a, b))
    else:
        assert run == 256 and (r, k) == (6656, 19968)
        local = [
            packed[:, lo * bits // 8 : hi * bits // 8].copy(),
            rs,
            lut,
            mad,
            cs[lo // 32 : hi // 32],
        ]
        checks = []
        for offset in (0, 256, r - run):
            a = decode(c, desc, r, k, arr, offset, run)[:, lo:hi]
            b = decode(c, desc, r, m, local, offset, run)
            checks.append((a, b))
    for a, b in checks:
        assert np.array_equal(a.view("u4"), b.view("u4")), (key, lo, hi)
    return sum(a.size for a, b in checks)


def check(path):
    c = Candidate("INT4", Path(path))
    results = {}
    for i in range(52):
        for name in ("ffn_gate_up", "ffn_down"):
            key = f"blk.{i}.{name}.weight"
            results[key] = [
                compare(c, key, lo, hi) for lo, hi in ((0, 10240), (10240, 19968))
            ]
    print(
        json.dumps(
            {
                "artifact": c.sha,
                "projection_count": len(results),
                "exact_words": sum(map(sum, results.values())),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        span(0, 9984)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted invalid historical split")
    for path in sys.argv[1:]:
        check(path)

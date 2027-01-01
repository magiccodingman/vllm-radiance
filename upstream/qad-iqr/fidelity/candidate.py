"""Standalone Muse V4 artifact readback for weight-only CPU evaluation."""

import ctypes as C
import json
from pathlib import Path

import numpy as np
import torch
from compose import Rad
from grids import VOCAB, digest, encoding
from weights import ROOT, unpack


class Candidate:
    def __init__(self, kind, path, pilot=False):
        self.path = Path(path)
        self.kind = kind
        self.obj = Rad(self.path)
        self.sha = digest(self.path)
        self.data = np.memmap(path, dtype="u1", mode="c")
        self.native = C.CDLL(str(ROOT / "scratch/decode.so")).decoded
        self.native.argtypes = [
            C.c_void_p,
            C.c_long,
            C.c_long,
            C.POINTER(C.c_void_p),
            C.c_long,
            C.c_long,
            C.c_void_p,
        ]
        self.plan = {
            d["name"]: d
            for d in map(
                json.loads,
                (ROOT / f"manifests/{kind}-donor3-plan.jsonl").read_text().splitlines(),
            )
        }
        if not pilot:
            rec = json.loads(self.path.with_suffix(".json").read_text())
            assert rec["sha256"] == self.sha and rec["bytes"] == len(self.data)
            assert (
                set(self.obj.items)
                == set(rec["weights"])
                == {
                    k
                    for k in self.plan
                    if k.startswith("blk.") or k in VOCAB or k == "output_norm.weight"
                }
            )
            meta = json.loads(
                (ROOT / f"candidates/{kind.lower()}-vocab/manifest.json").read_text()
            )
            for k in VOCAB:
                assert rec["weights"][k][1] == meta[k]["sha256"]
                assert self.obj.enc(self.obj.items[k]) == encoding(meta[k]["kind"])

    def arrays(self, key):
        r = self.obj.items[key]
        assert list(r[5 : 5 + r[4]]) == self.plan[key]["shape"]
        planes = [self.obj.plane(j) for j in range(r[15], r[15] + r[14])]
        assert all(
            0 <= a - r[16] <= r[17] - n and a + n <= self.data.size for a, n in planes
        )
        return [self.data[a : a + n] for a, n in planes]

    def vocab(self, key):
        p, s, o = self.arrays(key)
        n, k = self.plan[key]["shape"]
        assert (n, k) == (202048, 6656)
        if self.kind == "NVFP4":
            assert self.obj.enc(self.obj.items[key]) == encoding("NVFP4")
            codes = torch.from_numpy(p.reshape(n, k // 2))
            scales = torch.from_numpy(s.reshape(n, k // 16)).view(torch.float8_e4m3fn)
            scale2 = torch.from_numpy(o.view("<f4"))
            out = torch.empty(n, k, dtype=torch.bfloat16)
            for i in range(0, n, 2048):
                out[i : i + 2048] = unpack(
                    "NVFP4", codes[i : i + 2048], scales[i : i + 2048], scale2
                )
            return out
        assert self.obj.enc(self.obj.items[key]) == encoding("INT4")
        parts = [torch.from_numpy(p.reshape(n, k // 2))] + [
            torch.from_numpy(a.view("<f2").reshape(n, k // 256)) for a in (s, o)
        ]
        out = torch.empty(n, k, dtype=torch.bfloat16)
        for i in range(0, n, 2048):
            out[i : i + 2048] = unpack("INT4", *(a[i : i + 2048] for a in parts))
        return out

    def read(self, key):
        arrays = self.arrays(key)
        if self.obj.enc(self.obj.items[key]) == self.obj.enc(
            self.obj.items["output_norm.weight"]
        ):
            assert len(arrays) == 1 and arrays[0].size == 2 * np.prod(
                self.plan[key]["shape"]
            )
            return (
                torch.from_numpy(arrays[0].view("<i2").copy())
                .view(torch.bfloat16)
                .reshape(self.plan[key]["shape"])
            )
        r, c = self.plan[key]["shape"]
        enc = self.obj.enc(self.obj.items[key])
        ptrs = (C.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
        w = torch.empty(r, c, dtype=torch.bfloat16)
        for i in range(0, r, 4096):
            f = np.empty((min(4096, r - i), c), dtype="f4")
            assert self.native(enc, r, c, ptrs, i, len(f), f.ctypes.data) == 0
            assert np.isfinite(f).all()
            w[i : i + len(f)] = torch.from_numpy(f)
        return w

    def load_layer(self, layer, i):
        params = {}
        for k, d in self.plan.items():
            if not k.startswith(f"blk.{i}."):
                continue
            w = self.read(k)
            for t, v in zip(
                d["pieces"], w.split([p["shape"][0] for p in d["pieces"]]), strict=True
            ):
                name = t["tensor"].split(f"layers.{i}.")[1]
                assert name not in params and list(v.shape) == t["shape"]
                params[name] = v
        layer.load_state_dict(params, strict=True, assign=True)

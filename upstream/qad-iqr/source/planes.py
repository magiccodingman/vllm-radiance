"""Bounded unpacking for Muse native trellises and IQ8R, returning rotated FP32 coefficients."""

from collections import defaultdict
from pathlib import Path
import numpy as np, torch, re, json
from weights import ROOT


def fwht(x):
    x = x.float().reshape(-1, 128)
    for b in (1, 2, 4, 8, 16, 32, 64):
        a, z = x.reshape(-1, 2, b).unbind(1)
        x = torch.stack([a + z, a - z], 1)
    return x.reshape(-1, 128)


class Packed:
    def __init__(self, recipe, phase="complete", kind="INT4"):
        self.recipe = recipe
        self.plan = {
            d["name"]: d
            for d in map(
                json.loads,
                (ROOT / f"manifests/{recipe}-plan.jsonl").read_text().splitlines(),
            )
        }
        self.rad = ROOT / f"candidates/{kind}-{recipe}.rad"
        self.planes = defaultdict(list)
        for row in (
            (ROOT / f"manifests/{kind}-{recipe}-{phase}.planes")
            .read_text()
            .splitlines()
        ):
            off, n, name = row.split()
            assert name in self.plan and int(off) + int(n) <= self.rad.stat().st_size
            self.planes[name].append((int(off), int(n)))
        if phase == "complete":
            if recipe != "iq8r" and "output.weight" not in self.planes:
                self.plan = {
                    k: v
                    for k, v in self.plan.items()
                    if k.startswith("blk.") or k == "output_norm.weight"
                }
                assert len(self.plan) == 573
            assert set(self.planes) == set(self.plan)

    def array(self, name, i, dtype, shape):
        off, n = self.planes[name][i]
        assert np.prod(shape) * np.dtype(dtype).itemsize == n, (name, i, shape, n)
        return torch.from_numpy(
            np.memmap(self.rad, mode="c", offset=off, dtype=dtype, shape=shape)
        )

    def blocks(self, name, device, first_only=False):
        r, c = self.plan[name]["shape"]
        if self.recipe == "iq8r":
            codes = self.array(name, 0, "i1", (r, c))
            scale = self.array(name, 1, "u1", (r, c // 256))
            scale2 = self.array(name, 2, "<i2", (r, 1)).view(torch.bfloat16)
            for start in range(0, r, 512):
                sl = slice(start, start + 512)
                s = scale[sl].to(device).float() * scale2[sl].to(device).float()
                yield (
                    codes[sl].to(device).view(-1, c // 256, 256).float() * s[:, :, None]
                ).reshape(-1, c)
                if first_only:
                    return
            return
        opt = self.plan[name]["stored"]
        b = int(re.search("codes=u([45])", opt)[1])
        step = int(re.search("tcq_rows=([0-9]+)", opt)[1])
        codes = self.array(name, 0, "u1", (r, c * b // 8))
        table = self.array(name, 2, "i1", (65536,)).to(device)
        col = len(self.planes[name]) == 5
        if col:
            sr = self.array(name, 1, "<f4", (r, 1)).to(device)
            sc = self.array(name, 4, "<f4", (1, c // 128)).to(device)
        else:
            sr = (
                self.array(name, 1, "<i2", (r, c // 128))
                .view(torch.bfloat16)
                .to(device)
                .float()
            )
        for start in range(0, r, step):
            sl = slice(start, start + step)
            raw = codes[sl].to(device).view(-1, b).int()
            octets = []
            for i in range(8):
                j, shift = divmod(i * b, 8)
                v = raw[:, j] >> shift
                if shift + b > 8:
                    v = v | (raw[:, j + 1] << (8 - shift))
                octets.append(v & ((1 << b) - 1))
            stream = torch.stack(octets, 1).reshape(-1, c)
            state = stream
            for i in (1, 2, 3):
                state = state | (stream.roll(i, 0) << (i * b))
            val = table[(state & 65535).long()].float().view(-1, c // 128, 128)
            s = sr[sl] * sc if col else sr[sl]
            yield (val * s[:, :, None]).reshape(-1, c)
            if first_only:
                return

    def layer(self, index, device):
        maps = {}
        for name, p in self.plan.items():
            if not name.startswith(f"blk.{index}.") or p["stored"] == "as is":
                continue
            rotated = torch.cat(list(self.blocks(name, device)))
            assert list(rotated.shape) == p["shape"]
            sizes = [m["shape"][0] for m in p["pieces"]]
            for m, w in zip(p["pieces"], rotated.split(sizes), strict=True):
                maps[
                    m["tensor"].split(f"layers.{index}.")[1].removesuffix(".weight")
                ] = w
        assert len(maps) == 8
        return maps

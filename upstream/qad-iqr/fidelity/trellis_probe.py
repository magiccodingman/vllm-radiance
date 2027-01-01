"""V4 4-bit K/V local search. Change one symbol and price all four affected outputs."""

import hashlib
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
import torch
from planes import fwht
from weights import Source

from candidate import Candidate
from device_bound import bound
from fast_decode import FORMATS
from refit.fit import SITES, check, gram


def transform(x):
    return fwht(x).view_as(x)


def search(cand, src, i, h, suffix, exact=False):
    key = f"blk.{i}.{suffix}.weight"
    a = cand.arrays(key)
    enc = cand.obj.enc(cand.obj.items[key])
    check(FORMATS[hashlib.sha256(enc).hexdigest()] == (4, 128), key)
    n, k = cand.plan[key]["shape"]
    check(n % 128 == 0 and k % 128 == 0, key)
    teacher = torch.cat(
        [src.get(p["tensor"], "cuda") for p in cand.plan[key]["pieces"]]
    ).float()
    raw, rs, table, _, cs = [torch.from_numpy(x).cuda() for x in a]
    raw = raw.view(n, -1)
    sym = torch.stack((raw & 15, raw >> 4), -1).reshape(n // 128, 128, k).int()
    state = sym.clone()
    for d in range(1, 4):
        state |= sym.roll(d, 1) << (4 * d)
    lut = table.view(torch.int8).float()
    scale = (
        (rs.view(torch.float32)[:, None] * cs.view(torch.float32)[None, :])
        .repeat_interleave(128, 1)
        .view_as(sym)
    )
    q = transform(lut[state] * scale).reshape(n, k).bfloat16().float()
    check(torch.equal(q, cand.read(key).cuda().float()), key)
    err = q - teacher
    proj = err @ h
    old = (err * proj).sum(dtype=torch.float64)
    grad = transform(proj).view_as(sym)
    # Unnormalized FWHT. Diagonal of F H F^T uses only on-block moments.
    j = torch.arange(k // 128, device="cuda")
    block = h.reshape(k // 128, 128, k // 128, 128)[j, :, j, :]
    diag = (
        transform(transform(block).transpose(1, 2).contiguous())
        .diagonal(dim1=1, dim2=2)
        .reshape(1, 1, k)
    )
    check(bool((diag > 0).all()), key)
    best = torch.zeros_like(grad)
    delta = torch.zeros_like(sym)
    for diff in range(1, 16):
        cost = torch.zeros_like(grad)
        for d in range(4):
            change = (lut[state ^ (diff << (4 * d))] - lut[state]) * scale
            cost += (change * (2 * grad + diag * change)).roll(-d, 1)
        delta = torch.where(cost < best, diff, delta)
        best = torch.minimum(cost, best)
    # Select a non-overlapping set along the circular trellis, including both seams.
    keep = best < 0
    for d in range(1, 4):
        keep &= (best < best.roll(d, 1)) & (best < best.roll(-d, 1))

    if exact:
        # Re-score a single symbol through the actual BF16 boundary. Each
        # symbol affects four rows in one 128-wide block, so compute the
        # quadratic term in that block and the linear term with full H.
        ids, rows, cols = torch.where(keep)
        actual = torch.zeros_like(best)
        f = lut[state] * scale
        for start in range(0, len(ids), 512):
            sl = slice(start, start + 512)
            a0, r0, j0 = ids[sl], rows[sl], cols[sl]
            col = j0 // 128
            ix = col[:, None] * 128 + torch.arange(128, device="cuda")
            rowdiff = delta[a0, r0, j0]
            for d in range(4):
                rr = (r0 + d) % 128
                absolute = a0 * 128 + rr
                local = f[a0[:, None], rr[:, None], ix]
                local[torch.arange(len(a0), device="cuda"), j0 % 128] = (
                    lut[state[a0, rr, j0] ^ (rowdiff << (4 * d))] * scale[a0, rr, j0]
                )
                step = transform(local).bfloat16().float() - q[absolute[:, None], ix]
                linear = proj[absolute[:, None], ix]
                quadratic = torch.bmm(step[:, None, :], block[col]).squeeze(1)
                actual[a0, r0, j0] += (step * (2 * linear + quadratic)).sum(1)
        # With at most one accepted change touching a row no cross term
        # between independent proposals survives.
        v, u = actual.min(-1)
        take = v < 0
        for d in range(1, 4):
            take &= (v < v.roll(d, 1)) & (v < v.roll(-d, 1))
        keep = torch.zeros_like(keep).scatter_(2, u.unsqueeze(-1), take.unsqueeze(-1))

    def evaluate(t):
        trial = sym ^ torch.where(t, delta, 0)
        b = trial.view(n, k).byte()
        packed = (b[:, 0::2] | (b[:, 1::2] << 4)).flatten().cpu().numpy()
        m = copy(cand)
        m.data = np.memmap(m.path, dtype="u1", mode="c")
        m.arrays(key)[0][:] = packed
        new = m.read(key).cuda().float() - teacher
        loss = ((new @ h) * new).sum(dtype=torch.float64)
        return float(1 - loss / old), packed

    gain, packed = evaluate(keep)
    count = int(keep.sum())
    if gain <= 0 and count and not exact:
        keep &= best < best[keep].median()
        gain, packed = evaluate(keep)
    print(
        key,
        "proposals",
        count,
        "kept",
        int(keep.sum()),
        "relative_local_gain",
        gain,
        flush=True,
    )
    return key, packed if gain > 0 else a[0].copy()


if __name__ == "__main__":
    bound()
    path = Path(sys.argv[1])
    check(not path.exists(), path)
    src = Source("INT4")
    m = Candidate("INT4", "/old/IQ3R-plus.rad")
    root = Path("calibration/INT4-full")
    rec = json.loads((root / "complete.json").read_text())
    patch = {"__sha256__": np.array(m.sha)}
    exact = "--exact" in sys.argv
    for i in map(int, [v for v in sys.argv[2:] if v != "--exact"]):
        h = torch.from_numpy(
            gram(
                root / f"gram.r0.blk.{i}.attn_k.bin",
                6656,
                rec["layers"][i][SITES["attn_k"]]["sha256"],
            )
        ).cuda()
        for suffix in ("attn_k", "attn_v"):
            key, v = search(m, src, i, h, suffix, exact)
            patch[key] = v
    with path.open("xb") as f:
        np.savez(f, **patch)

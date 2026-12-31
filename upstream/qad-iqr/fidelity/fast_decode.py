"""Optional GPU readback for the seven measured IQ3R static descriptors only."""

import hashlib
import time

import torch
import triton
import triton.language as tl

FORMATS = {
    "58ed8813e8754105a6db4a89e5644714682a95ce7e7b1db19551002f5cdabafe": (3, 1024),
    "eafce1f1cc7d1077da289e70beb1ce053d960d8df48f76230f826931410d3562": (4, 128),
    "7632a2f2dc811d94fe81a7776ee9357d1584f8c8e6c5620cb3b7c23ce7c6e3e9": (3, 256),
    "a7a523bc4c708cd0aca58dc747c2d560ec944a8034c1f42876be93dd8f4ee18b": (3, 512),
    "d7177a4c61d1a9779fc7ef54cd3fad1979c329f72a13e757bb58662353c84e25": (4, 1024),
    "34d6372c3aed5642b10fa2933b8d0fa6923478c0c5c7fba7468e608a99641196": (4, 256),
    "adca8003a6e462251434caa3b1e815577620917e6e6ba3ee21056f8e92dfbc86": (4, 512),
}


@triton.jit
def _read(codes, rs, lut, cs, out, C: tl.constexpr, B: tl.constexpr, T: tl.constexpr):
    p = tl.program_id(0)
    row = p // (C // 128)
    block = p % (C // 128)
    j = tl.arange(0, 128)
    state = tl.full((128,), 0, tl.int32)
    for i in tl.static_range((16 + B - 1) // B):
        r = row // T * T + (row + T - i) % T
        pos = codes + r * (C * B // 8) + block * (16 * B) + j * B // 8
        v = tl.load(pos).to(tl.int32)
        if B == 3:
            v = v | (
                tl.load(pos + 1, mask=j * B // 8 < 16 * B - 1, other=0).to(tl.int32)
                << 8
            )
        state = state | (((v >> ((j * B) % 8)) & ((1 << B) - 1)) << (i * B))
    scale = tl.load(rs + row) * tl.load(cs + block)
    x = tl.load(lut + (state & 65535)).to(tl.float32) * scale
    for b in tl.static_range(7):
        a, z = tl.split(tl.permute(tl.reshape(x, (64 >> b, 2, 1 << b)), (0, 2, 1)))
        x = tl.reshape(tl.permute(tl.join(a + z, a - z), (0, 2, 1)), (128,))
    tl.store(out + p * 128 + j, x)


def read(cand, key):
    identity = hashlib.sha256(cand.obj.enc(cand.obj.items[key])).hexdigest()
    if identity not in FORMATS:
        return cand.read(key).cuda()
    bits, run = FORMATS[identity]
    r, c = cand.plan[key]["shape"]
    arrays = cand.arrays(key)
    if (
        r % run
        or c % 128
        or r * c >= 2**31
        or [a.size for a in arrays] != [r * c * bits // 8, 4 * r, 65536, 8, c // 32]
    ):
        raise ValueError(key)
    code, s, table, _, col = arrays
    args = [
        torch.from_numpy(v.copy()).cuda()
        for v in (code, s.view("<f4"), table.view("i1"), col.view("<f4"))
    ]
    out = torch.empty((r, c), device="cuda", dtype=torch.bfloat16)
    _read[(r * c // 128,)](
        *args, out, c, bits, run, num_warps=1, enable_fp_fusion=False
    )
    return out


if __name__ == "__main__":
    from candidate import Candidate
    from device_bound import bound

    bound()
    m = Candidate("INT4", "/old/IQ3R-plus.rad")
    seen = set()
    for key, item in m.obj.items.items():
        enc = hashlib.sha256(m.obj.enc(item)).hexdigest()
        if enc not in FORMATS or (enc, tuple(item[5:7])) in seen:
            continue
        seen.add((enc, tuple(item[5:7])))
        t = time.monotonic()
        ref = m.read(key).cuda()
        torch.cuda.synchronize()
        end = time.monotonic()
        actual = read(m, key)
        if not torch.equal(actual.view(torch.int16), ref.view(torch.int16)):
            raise ValueError((key, (actual != ref).sum().item()))
        t2 = time.monotonic()
        read(m, key)
        torch.cuda.synchronize()
        print(key, ref.numel(), end - t, time.monotonic() - t2, flush=True)
    assert {k for k, _ in seen} == set(FORMATS)

"""Bounded PyTorch reference for the pinned Qwen4 expert weights.

Each read decodes one projection on CPU. Never register as a serving fallback.
The trellis seam follows StillDeadcode libquant/lq_grid.cpp:grid_tcq_decode.
"""

import torch
from radiance_iqr import shard


def _tensor(weight, f, plane, dtype):
    return torch.frombuffer(bytearray(weight.read(f, plane)), dtype=dtype)


def decode(weight, f):
    n, k = weight.shape
    if (n, k) not in ((1024, 2048), (2048, 512)):
        raise ValueError("unrecognised Qwen4 expert geometry")
    if weight.encoding == 0:
        return _tensor(weight, f, 0, torch.bfloat16).view(n, k).float()
    if weight.encoding != 7:
        raise ValueError("not a pinned IQ5R expert")
    packed = _tensor(weight, f, 0, torch.uint8).reshape(n, -1)
    # 8 consecutive 5-bit codes in every 5 bytes, LSB first.
    bits = torch.arange(k) * 5
    pos = bits // 8
    words = packed[:, pos].int() | (
        packed[:, (pos + 1).clamp_max(packed.size(1) - 1)].int() << 8
    )
    codes = ((words >> (bits.int() % 8)) & 31).view(-1, 128, k)
    state = codes.clone()
    for shift in (1, 2, 3):
        state |= codes.roll(shift, dims=1) << (5 * shift)
    state = (state & 65535).view(n, k)
    table = _tensor(weight, f, 2, torch.int8)
    a, b = _tensor(weight, f, 3, torch.int32).tolist()
    h = (torch.arange(65536, dtype=torch.int64) * (a & 0xFFFFFF) + b) & 0x3F3F3F3F
    grid = sum((h >> i) & 255 for i in (0, 8, 16, 24)) - 126
    if not torch.equal(grid, table.long()):
        raise ValueError("trellis table and MAD coefficients disagree")
    row = _tensor(weight, f, 1, torch.float32).view(n, 1)
    col = _tensor(weight, f, 4, torch.float32).view(1, k // 128)
    x = table[state].view(n, -1, 128).float() * (row * col).unsqueeze(-1)
    for step in (1, 2, 4, 8, 16, 32, 64):
        l, r = x.view(-1, 2, step).unbind(1)
        x = torch.stack((l + r, l - r), dim=1)
    return x.view(n, k)


def expert(weights, f, layer, expert_id, tp, rank):
    """vLLM logical w13 and w2 layout before kernel-specific repacking."""
    out = {}
    for kind, key in (("gate_up", "w13_weight"), ("down", "w2_weight")):
        rows, (lo, hi) = shard(kind, tp, rank)
        weight = weights[f"blk.{layer}.ffn_{kind}_exps.{expert_id}.weight"]
        x = decode(weight, f)
        out[key] = torch.cat([x[i:j, lo:hi] for i, j in rows])
    return out


def packed_shard(weight, f, kind, tp, rank):
    """Partition all planes without requantization. Keep cyclic runs intact."""
    rows, (lo, hi) = shard(kind, tp, rank)
    n, k = weight.shape
    if (n, k) != ((1024, 2048) if kind == "gate_up" else (2048, 512)):
        raise ValueError("projection mismatch")

    def split(tensor):
        return torch.cat([tensor[i:j] for i, j in rows], dim=0)

    if weight.encoding == 0:
        return {
            "bf16": split(_tensor(weight, f, 0, torch.bfloat16).view(n, k)[:, lo:hi])
        }
    if weight.encoding != 7:
        raise ValueError("unsupported expert encoding")
    codes = _tensor(weight, f, 0, torch.uint8).view(n, k * 5 // 8)
    return {
        "codes": split(codes[:, lo * 5 // 8 : hi * 5 // 8]),
        "scale": split(_tensor(weight, f, 1, torch.float32)),
        "table": _tensor(weight, f, 2, torch.int8),
        "mad": _tensor(weight, f, 3, torch.int32),
        "col": _tensor(weight, f, 4, torch.float32)[lo // 128 : hi // 128],
    }


def layout_tile(codes):
    """CPU equivalent of StillDeadcode iqr_trellis_tile for one 16x128 tile."""
    if codes.shape != (16, 80) or codes.dtype != torch.uint8:
        raise ValueError("expected 16 rows of 128 packed u5 codes")
    bits = ((codes.unsqueeze(-1) >> torch.arange(8)) & 1).view(16, 128, 5)
    ordered = bits.flip(0).transpose(0, 1).reshape(-1, 8)
    return (ordered << torch.arange(8)).sum(-1).byte()


def pack_native(library, f, weights, layer, expert_id, kind, tp, rank):
    """Produce rank-local CPU tensors in the R9700 plugin layout for a routed expert."""
    import ctypes as ct

    name = f"blk.{layer}.ffn_{kind}_exps.{expert_id}.weight"
    raw = packed_shard(weights[name], f, kind, tp, rank)
    if "bf16" in raw:
        return raw
    f.seek(8450240 + 7 * 568)
    enc = f.read(568)
    planes = [
        raw[key].contiguous() for key in ("codes", "scale", "table", "mad", "col")
    ]
    n, width = planes[0].shape
    k = width * 8 // 5
    fn = library.pack_iq5
    fn.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_int64),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_int64),
        ct.c_void_p,
    ]
    ptrs = (ct.c_void_p * 5)(*(p.data_ptr() for p in planes))
    sizes = (ct.c_int64 * 5)(*(p.nbytes for p in planes))
    out = {}
    for op, key in ((2, "weight"), (3, "scale")):
        dtype, size = ct.c_uint32(), ct.c_int64()
        args = (enc, len(enc), ptrs, sizes, n, k, op, ct.byref(dtype), ct.byref(size))
        rc = fn(*args, None)
        if rc or not (0 < size.value < 16 * 1024**2):
            raise ValueError(("layout", key, rc, size.value))
        buf = torch.zeros(size.value, dtype=torch.uint8, device="cpu")
        rc = fn(*args, buf.data_ptr())
        if rc:
            raise ValueError(("pack", key, rc))
        out[key] = (dtype.value, buf)
    return out


def draft_rows(f, weight, first, count):
    """Read an MXFP4 projection slice or the bundled affine U2 selector head."""
    if (
        weight.encoding not in (3, 4)
        or first < 0
        or count < 1
        or first + count > weight.shape[0]
    ):
        raise ValueError("unsupported draft slice")
    width = weight.shape[1]

    def read(plane, stride, dtype):
        raw = weight.read(f, plane, first * stride, count * stride)
        return torch.frombuffer(bytearray(raw), dtype=dtype).view(count, -1)

    if weight.encoding == 3:
        codes = read(0, width // 4, torch.uint8)
        scale = read(1, width // 64, torch.float16).float()
        zero = read(2, width // 128, torch.uint8).float()
        q = ((codes.unsqueeze(-1) >> torch.arange(0, 8, 2)) & 3).view(count, -1, 128)
        return ((q - zero.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(count, width)
    codes = read(0, width // 2, torch.uint8)
    scales = read(1, width // 32, torch.uint8).int()
    if (scales == 255).any():
        raise ValueError("invalid E8M0 scale")
    q = torch.stack((codes & 15, codes >> 4), dim=-1).view(count, -1, 32)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[q.long() & 7]
    signed = torch.where(q >= 8, -mag, mag)
    return torch.ldexp(signed, (scales - 127).unsqueeze(-1)).view(count, width)


def pack_bank(host, f, weights, layer, ids, kind, workers=1, *, tp=1, rank=0):
    """Pack rank-local experts in ID order. Every worker needs its own seek position."""
    from concurrent.futures import ThreadPoolExecutor

    if workers == 1:
        return [pack_native(host, f, weights, layer, i, kind, tp, rank) for i in ids]
    if not 2 <= workers <= 8:
        raise ValueError("expected 1-8 packing workers")

    def group(chunk):
        with open(f"/proc/self/fd/{f.fileno()}", "rb") as stream:
            return [
                pack_native(host, stream, weights, layer, i, kind, tp, rank) for i in chunk
            ]

    stride = (len(ids) + workers - 1) // workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = pool.map(
            group, (ids[j : j + stride] for j in range(0, len(ids), stride))
        )
        return [entry for chunk in chunks for entry in chunk]

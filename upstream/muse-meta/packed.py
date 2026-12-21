"""Research W4A16 kernels for Meta Muse Glimmer 1.5. No scale requantization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp4(u):
    # Positive E2M1 codes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    v = u.to(tl.int32) & 7
    bits = ((v + 252) << 22) | ((u.to(tl.int32) & 8) << 28)
    return tl.where(
        v < 2, tl.where((u & 8) != 0, -0.5, 0.5) * v, bits.to(tl.float32, bitcast=True)
    )


@triton.jit
def _packed(
    X,
    Q,
    S,
    Z,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    NV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    mi = tl.program_id(0) * BM + tl.arange(0, BM)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(X + mi[:, None] * K + k[None, :], mi[:, None] < M, 0.0)
        j = block * (BK // 2) + tl.arange(0, BK // 2)
        q = tl.load(Q + ni[:, None] * (K // 2) + j[None, :])
        if NV:
            s = tl.load(S + ni[:, None] * (K // 16) + j[None, :] // 8)
            lo = _fp4(q & 15) * s
            hi = _fp4(q >> 4) * s
        else:
            ix = ni * (K // 256) + block // (256 // BK)
            z = tl.load(Z + ix).to(tl.float32)[:, None]
            s = tl.load(S + ix).to(tl.float32)[:, None]
            lo = ((q & 15).to(tl.float32) + z) * s
            hi = ((q >> 4).to(tl.float32) + z) * s
        w = tl.interleave(lo, hi).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(Y + mi[:, None] * N + ni[None, :], acc, mi[:, None] < M)


def linear(x, q, s, z):
    n, half = q.shape
    k = 2 * half
    if n % 32 or k % 256 or x.shape[-1] != k or x.dtype != torch.bfloat16:
        raise ValueError((q.shape, x.shape, x.dtype))
    nv = z is None
    if s.shape != (n, k // (16 if nv else 256)) or (not nv and z.shape != s.shape):
        raise ValueError("bad packed metadata")
    y = x.new_empty((*x.shape[:-1], n))
    m = x.numel() // k
    if m:
        bm = 16 if m <= 16 else 64
        _packed[(triton.cdiv(m, bm), n // 32)](
            x.contiguous(), q, s, z, y, m, n, k, nv, bm, 32, 64, num_warps=4
        )
    return y


def decode(q, s, z):
    # Independent reference and vocabulary materialization.
    u = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    if z is None:
        values = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=torch.float32,
            device=q.device,
        )
        w = values[(u & 7).long()] * torch.where(u < 8, 1.0, -1.0)
        return (w.view(*s.shape, 16) * s.float().unsqueeze(-1)).flatten(-2).bfloat16()
    return (
        (
            (u.view(*s.shape, 256).float() + z.float().unsqueeze(-1))
            * s.float().unsqueeze(-1)
        )
        .flatten(-2)
        .bfloat16()
    )


def check_tile(q, s, z):
    """Compare real loaded rows against materialized BF16 for decode and prefill."""
    q, s, z = q[:128], s[:128], None if z is None else z[:128]
    w = decode(q, s, z)
    k = w.shape[1]
    x = torch.arange(64 * k, dtype=torch.float32, device=q.device).reshape(64, k)
    x = torch.sin(x * 0.00713).bfloat16()
    for n in (1, 4, 64):
        actual = linear(x[:n], q, s, z).float()
        ref = x[:n].float() @ w.float().T
        error = ((actual - ref).norm() / ref.norm()).item()
        if not error < 0.012:
            raise ValueError(("packed error", n, k, error))
        print("Muse packed probe", n, k, error, flush=True)

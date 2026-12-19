"""Compute BF16 exceptions only for selected sorted slots, on the live stream."""

import triton
import triton.language as tl


@triton.jit
def _protected(
    X,
    W,
    Y,
    Offsets,
    Sorted,
    Keys,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    DOWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    expert = tl.program_id(2)
    eid = tl.load(Keys + expert)
    start = tl.load(Offsets + eid) + tl.program_id(1) * BM
    end = tl.load(Offsets + eid + 1)
    if start >= end:
        return
    r = start + tl.arange(0, BM)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    if DOWN:
        src = r
    else:
        src = tl.load(Sorted + r, mask=r < end, other=0) // TOP
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(X + src[:, None] * K + k[None, :], mask=r[:, None] < end, other=0.0)
        b = tl.load(W + (expert * N + col[None, :]) * K + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(Y + r[:, None] * N + col[None, :], acc, mask=r[:, None] < end)


def replace(x, w, y, offsets, order, keys, top, down):
    # Cover even repeated expert IDs. The offsets determine active blocks.
    _protected[(y.size(1) // 64, triton.cdiv(order.numel(), 16), keys.numel())](
        x,
        w,
        y,
        offsets,
        order,
        keys,
        y.size(1),
        x.size(1),
        top,
        down,
        16,
        64,
        32,
        num_warps=2,
    )

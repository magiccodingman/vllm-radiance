"""Shared integer interval epilogue for staged and fused center kernels."""

import triton
import triton.language as tl

from bf16_integer_decode import round_words


@triton.jit
def interval_words(center, am, bm, pos, mask, n: tl.constexpr,
                   extra_coarse_radius=0, row=None, column=None):
    if row is None:
        row = pos // n
        column = pos % n
    a = row * 6
    b = column * 6
    base = tl.load(am + a, mask, 0) + tl.load(bm + b, mask, 0) - 8
    a1 = tl.load(am + a + 1, mask, 0).to(tl.uint32).to(tl.int64)
    ai = tl.load(am + a + 2, mask, 0).to(tl.int64)
    ar1 = tl.load(am + a + 3, mask, 0).to(tl.int64)
    ari = tl.load(am + a + 4, mask, 0).to(tl.int64)
    b1 = tl.load(bm + b + 1, mask, 0).to(tl.uint32).to(tl.int64)
    bi = tl.load(bm + b + 2, mask, 0).to(tl.int64)
    br1 = tl.load(bm + b + 3, mask, 0).to(tl.int64)
    bri = tl.load(bm + b + 4, mask, 0).to(tl.int64)
    valid = ((tl.load(am + a + 5, mask, 0) != 0) &
             (tl.load(bm + b + 5, mask, 0) != 0))
    radius = tl.minimum(ar1 * bi, ari * b1) + tl.minimum(a1 * bri, ai * br1)
    radius += (tl.minimum(ar1 * bri, ari * br1) + 255) >> 8
    radius += tl.cast(extra_coarse_radius, tl.int64) << 8
    estimate = center << 8
    low = estimate - radius
    high = estimate + radius
    lo_word = round_words((low >> 63).to(tl.uint64), low.to(tl.uint64), base)
    hi_word = round_words((high >> 63).to(tl.uint64), high.to(tl.uint64), base)
    return lo_word, lo_word == hi_word, valid


@triton.jit
def certify(center, am, bm, y, indices, count, pos, mask, n: tl.constexpr, capacity: tl.constexpr,
            extra_coarse_radius=0, row=None, column=None):
    lo_word, same, valid = interval_words(center, am, bm, pos, mask, n, extra_coarse_radius, row, column)
    tl.store(y + pos, tl.where(valid & same, lo_word, 0x7FC0), mask)
    deferred = mask & valid & ~same
    amount = tl.sum(deferred.to(tl.int32), axis=0)
    if amount > 0:
        first = tl.atomic_add(count, amount, sem="relaxed")
        location = first + tl.cumsum(deferred.to(tl.int32), axis=0) - 1
        tl.store(indices + location, pos, deferred & (location < capacity))

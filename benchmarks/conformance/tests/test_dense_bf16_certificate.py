"""Boundary, cancellation and independent exact checks for dense CPU certification."""
import numpy as np
import pytest

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles, direct_bf16_words


def test_direct_rounding():
    threshold = 2.0**128 - 2.0**119
    values = np.array([0., -0., 2.**-134, -2.**-134, 3*2.**-134,
                       np.nextafter(threshold, 0), threshold, np.nextafter(threshold, np.inf),
                       1+2.**-8, np.nextafter(1+2.**-8, np.inf)])
    assert direct_bf16_words(values).tolist() == [
        0, 0x8000, 0, 0x8000, 2, 0x7f7f, 0x7f80, 0x7f80, 0x3f80, 0x3f81]


def test_integer_fallback_at_midpoints_and_cancellation():
    lhs = np.zeros((5,256), dtype="<u2")
    # exact raw powers of two: 1, 2^-8, 2^-55, and 2^40.
    lhs[0,:3] = [0x3f80, 0x3b80, 0x2400]
    lhs[1] = lhs[0] | 0x8000
    lhs[2,:3] = [0x5380,0x3f80,0xd380]
    lhs[3,:2] = [0x3f80,0xbf80]
    lhs[4,:2] = [1, 0x8001]
    rhs = np.full((2,256), 0x3f80, dtype="<u2")
    rhs[1,:3] = [0x5380,0x3f80,0x5380]
    _, out, repairs = next(certified_tiles(lhs, rhs))
    assert repairs > 0
    assert out[0,0] == 0x3f81 and out[1,0] == 0xbf81
    assert out[2,1] == 0x3f80 and out[3,0] == out[4,0] == 0
    for i in range(len(lhs)):
        for j in range(len(rhs)):
            assert out[i,j] == exact_dot_bf16(lhs[i].tolist(), rhs[j].tolist())


def test_full_range_finite_random_words_match_integer_and_layout():
    rng = np.random.default_rng(813)
    def words(shape):
        raw = rng.integers(0, 65536, shape, dtype=np.uint16)
        raw[(raw & 0x7f80) == 0x7f80] = 1
        return raw
    lhs, rhs = words((17,47)), words((29,47))
    tiles = [tile for _, tile, _ in certified_tiles(lhs,rhs,tile_rows=6)]
    expected = [[exact_dot_bf16(a.tolist(), b.tolist()) for b in rhs] for a in lhs]
    assert np.array_equal(np.vstack(tiles), expected)


def test_nonfinite_and_zero_operands():
    arr = np.zeros((1,8),dtype=np.uint16)
    _, out, repairs = next(certified_tiles(arr,arr))
    assert out[0,0] == repairs == 0
    arr[0,0]=0x7f80
    with pytest.raises(ValueError, match="nonfinite"):
        next(certified_tiles(arr,arr))

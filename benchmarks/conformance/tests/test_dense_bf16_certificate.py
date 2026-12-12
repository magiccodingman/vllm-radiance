"""Boundary, cancellation and independent exact checks for dense CPU certification."""
import unittest

import numpy as np

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles, direct_bf16_words


class DenseBf16CertificateTests(unittest.TestCase):
    def test_direct_rounding(self):
        threshold = 2.0**128 - 2.0**119
        values = np.array([0., -0., 2.**-134, -2.**-134, 3*2.**-134,
                           np.nextafter(threshold, 0), threshold, np.nextafter(threshold, np.inf),
                           1+2.**-8, np.nextafter(1+2.**-8, np.inf)])
        self.assertEqual(direct_bf16_words(values).tolist(), [
            0, 0x8000, 0, 0x8000, 2, 0x7f7f, 0x7f80, 0x7f80, 0x3f80, 0x3f81])

    def test_integer_fallback_at_midpoints_and_cancellation(self):
        lhs = np.zeros((5, 256), dtype="<u2")
        # Exact raw powers of two: 1, 2^-8, 2^-55, and 2^40.
        lhs[0, :3] = [0x3f80, 0x3b80, 0x2400]
        lhs[1] = lhs[0] | 0x8000
        lhs[2, :3] = [0x5380, 0x3f80, 0xd380]
        lhs[3, :2] = [0x3f80, 0xbf80]
        lhs[4, :2] = [1, 0x8001]
        rhs = np.full((2, 256), 0x3f80, dtype="<u2")
        rhs[1, :3] = [0x5380, 0x3f80, 0x5380]
        _, out, repairs = next(certified_tiles(lhs, rhs))
        self.assertGreater(repairs, 0)
        self.assertEqual(out[:, 0][[0, 1, 3, 4]].tolist(), [0x3f81, 0xbf81, 0, 0])
        self.assertEqual(out[2, 1], 0x3f80)
        for i, row in enumerate(lhs):
            for j, weight in enumerate(rhs):
                self.assertEqual(out[i, j], exact_dot_bf16(row.tolist(), weight.tolist()))

    def test_full_range_finite_random_words_match_integer_and_layout(self):
        rng = np.random.default_rng(813)

        def words(shape):
            raw = rng.integers(0, 65536, shape, dtype=np.uint16)
            raw[(raw & 0x7f80) == 0x7f80] = 1
            return raw

        lhs, rhs = words((17, 47)), words((29, 47))
        tiles = [tile for _, tile, _ in certified_tiles(lhs, rhs, tile_rows=6)]
        expected = [[exact_dot_bf16(a.tolist(), b.tolist()) for b in rhs] for a in lhs]
        np.testing.assert_array_equal(np.vstack(tiles), expected)

    def test_nonfinite_and_zero_operands(self):
        arr = np.zeros((1, 8), dtype=np.uint16)
        _, out, repairs = next(certified_tiles(arr, arr))
        self.assertEqual(out[0, 0], 0)
        self.assertEqual(repairs, 0)
        arr[0, 0] = 0x7f80
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            next(certified_tiles(arr, arr))


if __name__ == "__main__":
    unittest.main()

"""CPU checks for selection, accounting and disk alignment. No model required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from check_disk_tier import span
from heat import activity, rank, simulate
from radiance_iqr import Weight


class HeatTest(unittest.TestCase):
    def test_distinct_and_masked(self):
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / "step.npz"
            ids = np.full((40, 2, 256), 254, dtype=np.uint8)
            ids[:, :, :2] = 11
            ids[:, 1, 2] = 33
            np.savez(f, ids=ids, widths=np.array([2, 3]), prefill=np.zeros((40, 256)))
            x, _ = activity(f)
            self.assertEqual(x.sum(axis=1).tolist(), [40, 80])
            self.assertFalse(x[:, 254::256].any())

    def test_priority(self):
        cold = rank([(np.array([[1, 0, 1, 0]], dtype=bool), np.zeros(4))], [1])
        self.assertEqual(cold.tolist(), [3, 0, 2])

    def test_promotion(self):
        x = np.array([[1, 0, 0]] * 8, dtype=bool)
        fixed = simulate(x, np.arange(3), 1, 0)
        moves = simulate(x, np.arange(3), 1, 1)
        self.assertEqual(moves["promotions"], 1)
        self.assertLess(moves["logical_mib_step"], fixed["logical_mib_step"])

    def test_direct_span(self):
        self.assertEqual(span(Weight((), 7, ((4608, 4096),))), (4096, 8192, 512, 4096))
        with self.assertRaises(ValueError):
            span(Weight((), 0, ((4608, 4096),)))

"""CPU-only checks for the held-out comparator."""

import unittest

import numpy as np

from regression import compare


class Replay(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"tokens": n + 1, "score_from": 0, "row0": start}
            for n, start in [(1024, 0), (64512, 1024)]
        ]
        self.x = np.full((65536, 5), 0.25)
        self.x[:, 1] = 1
        self.x[:, 3:] = -1

    def test_weight_by_positions(self):
        y = self.x.copy()
        y[:1024, 0] = 0.5
        y[1024:, 0] = 0.125
        r = compare(self.x, y, self.docs)
        self.assertEqual(r["improved"], 1)
        self.assertAlmostEqual(r["reduction_pct"], 100 * (1 - 67 / 128))
        self.assertEqual(r["document_interval_pct"], [-100.0, 50.0])

    def test_teacher_drift(self):
        for i in (2, 3):
            y = self.x.copy()
            y[-1, i] = 0
            with self.assertRaises(ValueError):
                compare(self.x, y, self.docs)

    def test_bad_records(self):
        for docs in (self.docs[:1], self.docs[::-1]):
            with self.assertRaises(ValueError):
                compare(self.x, self.x, docs)
        y = self.x.copy()
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compare(self.x, y, self.docs)

"""Exhaustively verify small signed budget problems."""

import itertools
import random
import unittest

from pricing.allocate import best


class Allocation(unittest.TestCase):
    def test_optimum(self):
        rng = random.Random(214)
        for _ in range(16):
            items = [
                (str(i), rng.choice((-16, -3, 1, 3, 16)), rng.randrange(-10, 20))
                for i in range(10)
            ]
            brute = max(
                sum(x[2] for x in chosen)
                for n in range(11)
                for chosen in itertools.combinations(items, n)
                if not sum(x[1] for x in chosen)
            )
            score, keys = best(items)
            self.assertEqual(score, brute)
            self.assertEqual(sum(d for k, d, _ in items if k in keys), 0)
            self.assertEqual(sum(g for k, _, g in items if k in keys), score)

    def test_invalid(self):
        for d, v in [(0, 1), (16, float("nan"))]:
            with self.assertRaises(ValueError):
                best([("x", d, v)])

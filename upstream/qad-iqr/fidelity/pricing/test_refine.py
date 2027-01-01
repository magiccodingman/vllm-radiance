import unittest

from pricing.refine import fit


class Refinement(unittest.TestCase):
    def test_credit(self):
        trials = [({"a", "b"}, 0.1), ({"b", "c"}, -0.1)]
        scores = fit(trials)
        self.assertGreater(scores["a"], 0)
        self.assertLess(scores["c"], scores["b"])
        self.assertLessEqual(scores["b"], 0)
        self.assertEqual(scores.keys(), fit(trials[::-1]).keys())
        for key, value in fit(trials[::-1]).items():
            self.assertAlmostEqual(scores[key], value)

    def test_invalid(self):
        for data in ([], [(set(), 1)], [({"a"}, float("nan"))]):
            with self.assertRaises(ValueError):
                fit(data)

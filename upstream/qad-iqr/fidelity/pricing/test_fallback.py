import unittest

from pricing.fallback import decide


class Gate(unittest.TestCase):
    def setUp(self):
        self.old = "a" * 64
        self.new = "b" * 64
        self.data = {
            "control": self.old,
            "candidate": self.new,
            "same_budget": True,
            "compatible": True,
            "independent": True,
            "paired": True,
        }
        for p in ("screen", "confirm", "fresh", "heldout"):
            self.data[p] = {
                "mean": [0.03, 0.02],
                "p99": [0.3, 0.3],
                "flips": [12, 11],
                "ppl": [2, 2],
                "lower_gain": 0.01,
            }
        for p in ("target", "adaptive"):
            self.data[p] = {
                "lost_tasks": [],
                "tasks": 35,
                "speed_ratios": {
                    w: [1, 1, 1]
                    for w in ("shared1", "shared16", "unique4", "unique32", "long1")
                },
            }

    def test_complete(self):
        self.assertEqual(decide(self.old, self.data)["selected"], self.new)

    def test_missing(self):
        for key in self.data:
            self.assertEqual(
                decide(self.old, {k: v for k, v in self.data.items() if k != key})[
                    "selected"
                ],
                self.old,
            )

    def test_regressions(self):
        for panel, key, value in [
            ("fresh", "mean", [0.02, float("nan")]),
            ("fresh", "lower_gain", 0),
            ("heldout", "p99", [0.3, 0.4]),
            ("heldout", "flips", [9, 10]),
            ("target", "lost_tasks", ["coding"]),
            ("adaptive", "speed_ratios", {"shared1": [1, 0.9, 0.9]}),
        ]:
            self.setUp()
            self.data[panel][key] = value
            self.assertEqual(decide(self.old, self.data)["selected"], self.old)

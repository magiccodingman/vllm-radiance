"""CPU regression checks for the opt-in resident vocabulary bracket."""

from pathlib import Path
import unittest

import torch

from prefill_projection_window_candidate import hash_head_weight, verify_head_weight


class HeadWeightBracketTests(unittest.TestCase):
    def setUp(self):
        self.weight = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
        self.expected = hash_head_weight(self.weight)
        self.root = Path(self.id())

    def check(self, step, weight=None):
        return verify_head_weight(self.root, 0, step, self.weight if weight is None else weight,
                                  self.expected, bracket=True)

    def test_hashes_opening_and_closing_placements(self):
        self.assertEqual([self.check(step) for step in (3, 6, 12, 21)], [True, False, False, True])
        self.assertEqual([self.check(step) for step in (3, 6, 12, 21)], [True, False, False, True])

    def test_rejects_replaced_shard(self):
        self.assertTrue(self.check(3))
        with self.assertRaisesRegex(ValueError, "weight identity"):
            self.check(6, self.weight.clone())

    def test_rejects_skipped_placement(self):
        self.assertTrue(self.check(3))
        with self.assertRaisesRegex(ValueError, "placement changed"):
            self.check(12)

    def test_detects_changed_inference_tensor_at_closing_hash(self):
        with torch.inference_mode():
            weight = self.weight.clone()
            self.assertTrue(self.check(3, weight))
            self.assertFalse(self.check(6, weight))
            self.assertFalse(self.check(12, weight))
            weight[0, 0] = 42
            with self.assertRaisesRegex(ValueError, "closing weight authentication"):
                self.check(21, weight)


if __name__ == "__main__":
    unittest.main()

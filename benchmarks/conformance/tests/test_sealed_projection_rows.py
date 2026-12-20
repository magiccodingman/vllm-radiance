"""CPU controls for scoped injection of numerically certified projection rows."""

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from qwen_r9700_lab.sealed_projection_rows import digest_bf16, substitute_projection_rows


@unittest.skipIf(torch is None, "requires PyTorch")
class SealedProjectionTest(unittest.TestCase):
    def setUp(self):
        self.source = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
        self.weight = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        self.stock = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)
        self.fixture = {
            "offsets": [0, 2],
            "input": self.source[[2, 4]],
            "stock": {6: self.stock[[2, 4]]},
            "canonical": self.stock[[2, 4]] + 7,
            "weight_sha256": digest_bf16(self.weight),
        }

    def apply(self, output, mode, *, focal=slice(2, 5)):
        return substitute_projection_rows(
            self.source, output, self.weight, fixture=self.fixture, focal=focal,
            packed=6, placement={6: 2}, span=3, max_rows=2, mode=mode,
        )

    def test_modes_and_unowned_rows(self):
        for mode in ("disabled", "noop", "canonical"):
            output = self.stock.clone()
            digest = self.apply(output, mode)
            expected = self.stock.clone()
            rows = self.fixture["canonical"] if mode == "canonical" else self.stock[[2, 4]]
            expected[[2, 4]] = rows
            self.assertTrue(torch.equal(output, expected))
            self.assertEqual(digest, digest_bf16(rows))

    def test_displaced_owner_wrong_rows_and_stale_stock_fail_before_mutation(self):
        output = self.stock.clone()
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.apply(output, "canonical", focal=slice(1, 4))
        self.fixture["input"] = self.fixture["input"].flip((0,))
        with self.assertRaisesRegex(ValueError, "input rows"):
            self.apply(output, "canonical")
        self.assertTrue(torch.equal(output, self.stock))
        self.fixture["input"] = self.source[[2, 4]]
        self.fixture["stock"][6] = self.fixture["stock"][6] + 1
        with self.assertRaisesRegex(ValueError, "stock rows"):
            self.apply(output, "canonical")
        self.assertTrue(torch.equal(output, self.stock))

    def test_checkpoint_mismatch_and_unsorted_offsets_reject(self):
        output = self.stock.clone()
        self.weight[0, 0] = 12
        with self.assertRaisesRegex(ValueError, "checkpoint weight"):
            self.apply(output, "canonical")
        self.fixture["offsets"] = [2, 0]
        with self.assertRaisesRegex(ValueError, "row order"):
            self.apply(output, "canonical")
        self.assertTrue(torch.equal(output, self.stock))

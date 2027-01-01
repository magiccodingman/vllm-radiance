"""CPU regression checks for the isolated research image."""

import unittest

import torch

from candidate import Candidate
from multiscale import batches
from norm_balance import factors, modified
from pricing.prices import BASE, OLD


class Probes(unittest.TestCase):
    def test_context_boundaries(self):
        data = torch.arange(131072)
        seq = list(batches(data))
        self.assertEqual(
            [tuple(s.shape) for s in seq], [(2, 512), (1, 1024), (1, 2048)] * 32
        )
        self.assertTrue(torch.equal(torch.cat([s.flatten() for s in seq]), data))

    def test_adjustment(self):
        # Same, disagreement, both up, both down and zero.
        x = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0]], dtype=torch.float64)
        y = torch.tensor(
            [[1, 1.2, 1.01, 0.9, 1], [1, 0.9, 1.08, 0.7, 1]], dtype=torch.float64
        )
        terms = torch.stack([x * x, x * y, y * y], dim=1)
        for mode in ("fit", "power"):
            torch.testing.assert_close(
                factors(terms, mode),
                torch.tensor([0.0, 0.0, 0.01, -0.03, 0.0], dtype=torch.float64),
            )
        with self.assertRaises(ValueError):
            factors(terms, "other")

    def test_private_patch(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import numpy as np

        base = Candidate("INT4", OLD / BASE)
        key = "blk.0.attn_post.weight"
        initial = base.read(key)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.npz"
            np.savez(
                path,
                __sha256__=base.sha,
                **{
                    f"blk.{i}.attn_post.weight": np.full(6656, 0.02, dtype=np.float32)
                    for i in range(52)
                },
            )
            with patch("norm_balance.Path", return_value=path.parent):
                path.rename(path.parent / "norm_fit.npz")
                c, changed = modified(base, "norm_fit_attn")
        self.assertEqual(len(changed), 52)
        self.assertTrue(torch.equal(initial, base.read(key)))
        self.assertFalse(torch.equal(initial, c.read(key)))
        self.assertTrue(
            torch.equal(
                base.read("blk.0.ffn_post.weight"), c.read("blk.0.ffn_post.weight")
            )
        )


if __name__ == "__main__":
    unittest.main()

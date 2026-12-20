"""Guarded CPU control for the focal-only dense HC-up intervention."""

import tempfile
import unittest
from pathlib import Path
import torch

from hc_up_dense_live import PREFIX_CORRECTIONS, apply_focal, guard_prefix
from assess_hc_up_dense_live import reference_index
from replay_qwen4_hc_projection import digest


class DenseLive(unittest.TestCase):
    def test_both_modes_and_peer_preservation(self):
        stock = torch.zeros(6,5,dtype=torch.bfloat16)
        exact = torch.ones(3,5,dtype=torch.bfloat16)
        baseline = stock.clone()
        self.assertEqual(apply_focal(stock[2:5], exact, "noop", digest, digest(exact)),digest(baseline[2:5]))
        self.assertTrue(torch.equal(stock,baseline))
        with self.assertRaisesRegex(ValueError,"certificate"):
            apply_focal(stock[2:5], exact, "candidate", digest, "stale")
        self.assertTrue(torch.equal(stock,baseline))
        self.assertEqual(apply_focal(stock[2:5],exact,"candidate",digest,digest(exact)),digest(exact))
        self.assertTrue(torch.equal(stock[:2],baseline[:2]))
        self.assertTrue(torch.equal(stock[5:],baseline[5:]))

    def test_prefix_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in PREFIX_CORRECTIONS:
                (root/name).touch()
            guard_prefix(root)
            (root/"qsa-layer2-gdn-qkvz-intervene-enabled").touch()
            with self.assertRaisesRegex(ValueError, "prefix"):
                guard_prefix(root)

    def test_submission_modes_never_cross(self):
        schedule = [2164]*3+[2168,2292,2292]
        with self.assertRaisesRegex(ValueError,"matched"):
            reference_index(schedule,3,2164)
        self.assertEqual(reference_index(schedule,5,2292),5)


if __name__ == "__main__":
    unittest.main()

"""CPU fixtures for the packaged IE-027 QSA selection boundary."""

import unittest

import torch
from radiance_qsa_order import order_selection


class OrderTests(unittest.TestCase):
    def test_prefill_ties_padding_and_peer_isolation(self):
        ids = torch.tensor([[2, 3], [1, -1], [2, 0]], dtype=torch.int32)
        scores = torch.tensor([[3., 3., 3., 9.], [1., 9., 8., 7.],
                               [0., -torch.inf, -torch.inf, 99.]])
        original = scores.clone()
        order_selection(ids, torch.tensor([4, 1, 3]), scores, True, 2048, 4)
        self.assertEqual(ids.tolist(), [[0, 3], [1, -1], [0, 1]])
        self.assertTrue(torch.equal(scores, original))

    def test_decode_keeps_membership_and_ignores_scores(self):
        ids = torch.tensor([[7, 2], [1, 0], [0, -1]], dtype=torch.int32)
        order_selection(ids, torch.tensor([8, 2, 1]), None, False, 2048, 4)
        self.assertEqual(ids.tolist(), [[2, 7], [1, 0], [0, -1]])

    def test_other_descriptors_and_noncompetitive_prefill(self):
        ids = torch.tensor([[1, 0]])
        for budget, ratio in [(1024, 4), (2048, 8)]:
            order_selection(ids, torch.tensor([4]), None, False, budget, ratio)
        order_selection(ids, torch.tensor([2]), torch.zeros(1, 2), True, 2048, 4)
        self.assertEqual(ids.tolist(), [[1, 0]])

    def test_fused_rejects_wrong_width_dtype_and_overlapping_rows(self):
        for invalid in (torch.zeros(1, 511, dtype=torch.int32),
                        torch.zeros(1, 512),
                        torch.zeros(1, 512, dtype=torch.int32).expand(2, -1)):
            with self.assertRaises(ValueError):
                order_selection(invalid, torch.ones(len(invalid), dtype=torch.int32),
                                None, False, 2048, 4, fused=True)

    def test_reject_wrong_row_count(self):
        with self.assertRaises(ValueError):
            order_selection(torch.zeros(2, 2), torch.ones(1), None, False, 2048, 4)


if __name__ == "__main__":
    unittest.main()

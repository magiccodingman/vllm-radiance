import unittest

from qwen_r9700_lab.verifier_row_ownership import query_spans, require_logit_owner


class VerifierRowOwnershipTest(unittest.TestCase):
    def test_four_logits_belong_only_to_focal_request(self):
        spans = query_spans(["peer", "focal"], [0, 6, 10], [1, 4], 10)
        for row in range(6, 10):
            self.assertEqual(require_logit_owner(spans, "focal", row).first_logit_row, 6)
        for owner, row in [("peer", 6), ("focal", 5), ("focal", 10), ("peer", 2)]:
            with self.subTest(owner=owner, row=row), self.assertRaises(ValueError):
                require_logit_owner(spans, owner, row)

    def test_out_of_span_logits_or_padding_are_rejected(self):
        for boundaries, logits, count in [([0, 3], [4], 3), ([0, 8], [4], 4)]:
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                query_spans(["focal"], boundaries, logits, count)

    def test_peer_order_changes_rows_without_changing_owner(self):
        spans = query_spans(["focal", "peer"], [0, 4, 10], [4, 1], 10)
        self.assertEqual(require_logit_owner(spans, "focal", 0).end_row, 4)
        with self.assertRaises(ValueError):
            require_logit_owner(spans, "focal", 6)

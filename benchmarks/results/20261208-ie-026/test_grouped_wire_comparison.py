"""Reject matching, incomplete wire captures before scoring parity."""
from copy import deepcopy
import unittest

from assess_grouped_wire import comparisons, OUTPUT_TOKENS


class WireComparisonTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(prompt_token_ids=[4], token_ids=[3] * OUTPUT_TOKENS,
                        text="ok", finish_reason="length", logprobs={
                            "token_logprobs": [-0.125] * OUTPUT_TOKENS,
                            "top_logprobs": [{"3": -0.125}] * OUTPUT_TOKENS,
                        })

    def test_positive_and_divergence(self):
        trial = deepcopy(self.row)
        trial["logprobs"]["token_logprobs"][17] = -0.25
        value, = comparisons([(self.row, trial)])
        self.assertEqual((value["first_selected"], value["max_abs"]), (17, 0.125))
        self.assertTrue(value["exact_top"])

    def test_identical_corruption_cannot_pass(self):
        for field, value in (("token_ids", []), ("top_logprobs", []),
                             ("top_logprobs", [{}] * OUTPUT_TOKENS),
                             ("token_logprobs", [float("nan")] * OUTPUT_TOKENS),
                             ("top_logprobs", [{"3": None}] * OUTPUT_TOKENS)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                row = deepcopy(self.row)
                dst = row if field == "token_ids" else row["logprobs"]
                dst[field] = value
                comparisons([(row, row)])

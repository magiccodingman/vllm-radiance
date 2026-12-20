"""CPU controls for the historical sparse consistency audit."""

import unittest
from unittest.mock import patch

import numpy as np

from audit_hc_up_sparse_consensus import screen


class SparseConsensus(unittest.TestCase):
    def setUp(self):
        self.lhs = np.array([[0x3f80, 0x3f80]], dtype=np.uint16)
        self.w = np.tile(self.lhs, (4,1))
        self.stock = np.array([[0x4000, 0x4001, 0x4002, 0x4003]], dtype=np.uint16)

    def test_consensus_disputed_and_excluded(self):
        record = screen(self.lhs, self.w, self.stock, np.array([[True, True, True, False]]), {(0,2)})
        self.assertEqual(record["integer_dots_checked"], 1)
        self.assertEqual([(x["row"], x["column"], x["integer_dot_word"]) for x in record["witnesses"]],
                         [(0, 1, 0x4000)])

    def test_approximate_shortlist_does_not_certify(self):
        with patch("audit_hc_up_sparse_consensus.short_list", return_value=np.zeros((1,4), dtype=np.uint16)):
            record = screen(self.lhs, self.w, self.stock, np.array([[True, False, False, False]]), set())
        self.assertEqual(record["integer_dots_checked"], 1)
        self.assertEqual(record["witnesses"], [])


if __name__ == "__main__":
    unittest.main()

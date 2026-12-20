"""CPU checks for evidence-only stock/candidate/exact witness collection."""

import json
from hashlib import sha256
import unittest
from pathlib import Path

import torch

from hc_up_partitioned_shadow import compare_packed_focal
from hc_up_witness_words import MANIFEST, MANIFEST_DIGEST, authenticated_words, classify, read_words, verify_operands
from replay_qwen4_hc_projection import digest


class WordReadback(unittest.TestCase):
    def test_manifest_and_wrong_plan(self):
        raw = Path(__file__).with_name(MANIFEST).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), MANIFEST_DIGEST)
        self.assertEqual(len(json.loads(raw)["equal_witnesses_both_ranks"]), 16)
        with self.assertRaisesRegex(ValueError, "rank or plan"):
            authenticated_words(0, b"stale")

    def test_read_bf16_bits_and_placement(self):
        x = torch.zeros(3,8192,dtype=torch.bfloat16)
        x.view(torch.int16)[2,33] = -1
        w = [dict(row=1,column=33,equal_stock_word=65535,integer_dot_word=12)]
        seen = []
        compare_packed_focal(torch.clone, x, 1, 2, digest, lambda y: seen.append(read_words(y,w)))
        self.assertEqual(seen, [[65535], [65535]])
        result = classify(w, seen[0], seen[1])
        self.assertFalse(result[0]["agrees"])
        with self.assertRaisesRegex(ValueError, "stock output changed"):
            classify(w,[12],[12])

    def test_operand_hashes(self):
        operand = torch.ones(8,256,dtype=torch.bfloat16)
        weight = torch.zeros(64,256,dtype=torch.bfloat16)
        w = [dict(row=1,column=33,input_row_sha256=digest(operand[1:2]),
                  weight_row_sha256=digest(weight[33:34]))]
        verify_operands(w, operand, weight, digest)
        operand[1,88] = 9
        with self.assertRaisesRegex(ValueError, "row custody"):
            verify_operands(w, operand, weight, digest)


if __name__ == "__main__":
    unittest.main()

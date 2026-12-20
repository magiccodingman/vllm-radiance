"""Fail closed when a candidate HC-up run loses custody of the observed operand."""
from copy import deepcopy
import unittest

from assess_layer3_hc_readback import check_frozen_inputs
from assess_layer2_recurrence_state import compare_history


class HyperconnectionReadbackTest(unittest.TestCase):
    def setUp(self):
        stages = ("combined", "normalized", "down", "silu", "up", "output")
        self.frozen = [
            {"stage": "combine-" + stage, "rank": 0, "history": ["digest"]}
            for stage in stages
        ]
        self.frozen[3]["replay"] = {
            "sha256": "operand", "shape": [2292, 256], "focal_start": 128
        }

    def test_hash_only_control_and_changed_output(self):
        candidate = deepcopy(self.frozen)
        del candidate[3]["replay"]
        candidate[-1]["history"] = ["intervened"]
        check_frozen_inputs("layer4-mlp", candidate, self.frozen)

    def test_broken_operand_chain(self):
        for defect in ("position", "shape", "digest", "missing-stage", "history", "rank"):
            with self.subTest(defect=defect):
                candidate = deepcopy(self.frozen)
                if defect == "missing-stage":
                    del candidate[1]
                elif defect == "history":
                    candidate[1]["history"] = ["wrong"]
                elif defect == "rank":
                    candidate[1]["rank"] = 1
                else:
                    field = {"position": "focal_start", "shape": "shape", "digest": "sha256"}[defect]
                    candidate[3]["replay"][field] = None
                with self.assertRaises(ValueError):
                    check_frozen_inputs("layer4-mlp", candidate, self.frozen)


class CausalHistoryTest(unittest.TestCase):
    def test_identical_invalid_digests_cannot_establish_parity(self):
        record = {"stage": "mlp-input", "dtype": "bfloat16", "row_shape": [256],
                  "history": [{"start": 0, "stop": 64, "sha256": "a"*64}]}
        self.assertEqual(compare_history(record, record, span=64), [])
        for digest in (None, "", "a"*63, "g"*64, 123):
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, "fingerprint"):
                record["history"][0]["sha256"] = digest
                compare_history(record, record, span=64)

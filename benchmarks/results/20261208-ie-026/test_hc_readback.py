"""Fail closed when a candidate HC-up run loses custody of the observed operand."""
from copy import deepcopy
import unittest

from assess_layer3_hc_readback import check_frozen_inputs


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

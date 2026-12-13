import json
from pathlib import Path
import unittest

from assess_qwen38_norm_invariance import validate


class HeldOutNormReceiptTest(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(
            Path(__file__).with_name("qwen38-holdout-norm12-replay.json").read_text()
        )

    def test_authentic_receipt(self):
        validate(self.receipt)

    def test_peer_row_error_cannot_pass_focal_agreement(self):
        cells = self.receipt["isolated_replay"][1]["candidates"]["fixed_row_fp64"]
        cells[-1]["panel_vs_fp64"] = 1
        with self.assertRaisesRegex(ValueError, "full-panel"):
            validate(self.receipt)

    def test_duplicate_geometry_cannot_pass(self):
        cells = self.receipt["isolated_replay"][0]["candidates"]["fixed_row_fp64"]
        cells[2] = cells[1]
        with self.assertRaisesRegex(ValueError, "geometry"):
            validate(self.receipt)

    def test_missing_negative_control_cannot_pass(self):
        self.receipt["isolated_replay"][0]["candidates"]["rounded_residual_negative"][0]["focal_vs_serial"] = 0
        with self.assertRaisesRegex(ValueError, "negative control"):
            validate(self.receipt)

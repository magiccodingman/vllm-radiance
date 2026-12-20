"""Fail closed when matched-input layer-five MoE scope is unproven."""

import json
from pathlib import Path
import tempfile
import unittest

from stage_layer5_moe_capture import stage


class MoECaptureAdmissionTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.reference = root / "mlp-candidate"
        self.target = root / "ie026-a12-layer5-moe-capture-fixture"
        self.reference.mkdir()
        self.target.mkdir()
        (self.reference / "exit-status.txt").write_text("0\n")
        (self.reference / "restored-stream.json").write_text("{}\n")
        self.receipt = self.reference / "assessment.json"
        self.report = {"run": self.reference.name, "mode": "candidate", "site": "mlp", "wires": [None] * 6,
                       "ranks": [{"rank": rank, "receipts": [
                           {"first_decoder_history_difference_vs_solo": "5:mlp-output"} for _ in range(6)
                       ]} for rank in (0, 1)]}

    def test_new_upstream_divergence_rejects_capture(self):
        self.report["ranks"][1]["receipts"][5]["first_decoder_history_difference_vs_solo"] = "5:mlp-input"
        self.receipt.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "not the first open boundary"):
            stage(self.reference, self.target)
        self.assertFalse(list(self.target.iterdir()))

    def test_missing_wave_rejects_capture(self):
        self.report["ranks"][0]["receipts"].pop()
        self.receipt.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage(self.reference, self.target)
        self.assertFalse(list(self.target.iterdir()))

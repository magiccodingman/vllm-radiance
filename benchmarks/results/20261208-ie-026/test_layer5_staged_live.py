"""CPU checks for the sealed layer-five serving diagnostic admission."""

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from layer5_staged_live import read_reference
from stage_layer5_staged_live import ANCHOR, HOOK, stage


class LayerFiveStagedTest(unittest.TestCase):
    def test_reference_covers_matched_placements_on_both_ranks(self):
        receipt = Path(__file__).with_name("a12-dense-layer5-hcup-screen.json")
        for rank in (0, 1):
            _, solo, solo_check = read_reference(receipt, rank, 2164, 0)
            _, mixed, mixed_check = read_reference(receipt, rank, 2292, 128)
            self.assertNotEqual(solo["input_sha256"], mixed["input_sha256"])
            self.assertEqual(solo_check["focal_candidate_sha256"],
                             mixed_check["focal_candidate_sha256"])

    def test_unsealed_reference_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "receipt.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "identity"):
                read_reference(path, 0, 2164, 0)

    def test_stage_preserves_stock_observation_and_limits_site(self):
        source = ("def operation():\n    if True:\n        if True:\n" + ANCHOR).encode()
        with self.assertRaisesRegex(ValueError, "frozen"):
            stage(source)
        with patch("stage_layer5_staged_live.SOURCE", sha256(source).hexdigest()):
            rendered = stage(source)
        self.assertIn(ANCHOR + '            if mlp_history_layer == 5 and history_site == "attention":', rendered)
        self.assertEqual(rendered.count("from layer5_staged_live import apply"), 1)

    def test_mlp_stage_preserves_existing_attention_hook(self):
        source = ("def operation():\n    if True:\n        if True:\n" + ANCHOR + HOOK).encode()
        with patch("stage_layer5_staged_live.ATTENTION_STAGED", sha256(source).hexdigest()):
            result = stage(source, mlp=True)
        self.assertIn(HOOK, result)
        self.assertIn('history_site == "mlp"', result)
        self.assertIn('mlp_history_positions, site="mlp")', result)


if __name__ == "__main__":
    unittest.main()

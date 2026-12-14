"""Tests for layer-30 state-entry evidence admission."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from assess_gdn30_stock_replay import entry_state


class GdnEntryReceiptTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.observer = self.root / "observer"
        self.observer.mkdir()
        self.frame = {"rank": 0, "step": 6, "slot": 1}
        self.packet = {"owners": ["peer", "focal"], "query_starts": [0, 4, 8]}
        self.state = {
            "rank": 0, "step": 6, "layer": 30, "kernel_width": 4,
            "owner_slots": [1], "owners": 2, "query_starts": [0, 4, 8],
            "conv_slots": 12, "recurrent_slots": 14, "history_tokens": 6,
            "states": [{"indices": [3, 4, 5, 6], "accepted_tokens": 2,
                        "history_window": [1, 4]}],
        }

    def assess(self):
        for prefix, value in (("packet", self.packet), ("gdn", self.state)):
            (self.observer / f"{prefix}-rank-0-step-006.json").write_text(json.dumps(value))
        return entry_state(self.root, self.frame)

    def test_admits_focal_state_and_expected_history(self):
        self.assertEqual(self.assess(), self.state["states"][0])

    def test_rejects_the_null_block_on_both_paths(self):
        for indices in ([0, 4, 5, 6], [3, 0, 5, 6]):
            with self.subTest(indices=indices):
                self.state["states"][0]["indices"] = indices
                with self.assertRaisesRegex(ValueError, "owner or read span"):
                    self.assess()

    def test_rejects_wrong_owner_or_cache_window(self):
        self.state["owner_slots"] = [0]
        with self.assertRaisesRegex(ValueError, "owner or read span"):
            self.assess()
        self.state["owner_slots"] = [1]
        self.state["states"][0]["history_window"] = [0, 3]
        with self.assertRaisesRegex(ValueError, "owner or read span"):
            self.assess()


if __name__ == "__main__":
    unittest.main()

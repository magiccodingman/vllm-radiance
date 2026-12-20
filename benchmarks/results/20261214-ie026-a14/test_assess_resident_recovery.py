"""Exercise rejection evidence checks without a running endpoint."""

import json
from pathlib import Path
import tempfile
import unittest

from assess_resident_recovery import EXPECTED_FAILURE, assess


class ResidentRecoveryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("first", "second", "panel-1", "panel-2", "negative-control", "observer/panel-2"):
            (self.root / name).mkdir(parents=True)
        for name in ("first", "second", "panel-1", "panel-2"):
            for wave in ("off-before", "on", "off-after"):
                self.write(f"{name}/{wave}.json", {"stable_solo": True})
        self.write("negative-control/off-before.json", {"stable_solo": False})
        self.write("restored-stream.json", {"done": True, "content_chunks": 1, "finish_events": 1})
        (self.root / "worker.log").write_text(EXPECTED_FAILURE + "\n")
        (self.root / "exit-status.txt").write_text("1\n")
        (self.root / "session-timing.tsv").write_text("4 restore_begin\n5 restore_end\n")
        rows = [(1, stage, True) for stage in ("transition", "off-before", "on", "off-after", "drain")]
        rows += [(2, "transition", True), (2, "off-before", False)]
        (self.root / "panel-timing.jsonl").write_text("".join(
            json.dumps({"panel": panel, "stage": name, "completed": completed}) + "\n"
            for panel, name, completed in rows
        ))

    def write(self, relative, value):
        (self.root / relative).write_text(json.dumps(value) + "\n")

    def assess(self):
        return assess(self.root, self.root / "first", self.root / "second")

    def test_expected_failure_and_verified_stream(self):
        result = self.assess()
        self.assertTrue(result["second_panel_rejected_before_capture"])
        self.assertEqual(result["exit_code"], 1)

    def test_wrong_failure_and_restoration_cannot_pass(self):
        self.write("restored-stream.json", {"done": False, "content_chunks": 1, "finish_events": 1})
        with self.assertRaisesRegex(ValueError, "complete streaming"):
            self.assess()
        (self.root / "worker.log").write_text("ValueError: an unrelated failure\n")
        with self.assertRaisesRegex(ValueError, "intended"):
            self.assess()

    def test_rejected_capture_cannot_pass(self):
        (self.root / "observer/panel-2/packet-rank-0-step-000.json").touch()
        with self.assertRaisesRegex(ValueError, "published capture"):
            self.assess()


if __name__ == "__main__":
    unittest.main()

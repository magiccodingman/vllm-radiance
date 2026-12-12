import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assess_dense_run_disposition import disposition, restore_check


class Disposition(unittest.TestCase):
    def test_exit_zero_does_not_clear_empty_or_mismatched_fidelity(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r/"exit-status.txt").write_text("0")
            (r/"restored-stream.json").write_text(json.dumps(dict(done=True,chunks=4,content_chunks=2,finish_events=1)))
            (r/"fault.txt").touch()
            (r/"host-watch.tsv").write_text("2026-12-11T00:00:00Z 50000000 0.0\n2026-12-11T00:00:02Z 49000000 0.01\n")
            with patch("assess_dense_run_disposition.custody_check"):
                for content in ("", "{", "{}", '{"frozen":"another-run"}'):
                    (r/"dense-fidelity.json").write_text(content)
                    a = disposition(r,r/"frozen")
                    self.assertFalse(a["eligible_for_offline_replay"])
                    self.assertEqual([k for k,v in a["checks"].items() if not v["passed"]], ["frozen_fidelity"])
                with patch("assess_dense_run_disposition.frozen_fidelity"):
                    self.assertTrue(disposition(r,r/"frozen")["eligible_for_offline_replay"])
                    (r/"watchdog-stop").touch()
                    self.assertFalse(disposition(r,r/"frozen")["eligible_for_offline_replay"])

    def test_restoration_requires_integer_finish_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for invalid in (True, 1.0, "1", 0, 2):
                with self.subTest(invalid=invalid):
                    receipt = dict(done=True, chunks=4, content_chunks=2, finish_events=invalid)
                    (root / "restored-stream.json").write_text(json.dumps(receipt))
                    with self.assertRaises(ValueError):
                        restore_check(root)

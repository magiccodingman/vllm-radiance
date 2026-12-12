import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assess_dense_run_disposition import disposition, restore_check, peer_history


class Disposition(unittest.TestCase):
    def test_exit_zero_does_not_clear_empty_or_mismatched_fidelity(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r/"exit-status.txt").write_text("0")
            (r/"restored-stream.json").write_text(json.dumps(dict(done=True,chunks=4,content_chunks=2,finish_events=1)))
            (r/"fault.txt").touch()
            (r/"host-watch.tsv").write_text("2026-12-11T00:00:00Z 50000000 0.0\n2026-12-11T00:00:02Z 49000000 0.01\n")
            with patch("assess_dense_run_disposition.custody_check"), patch("assess_dense_run_disposition.peer_history"):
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

    def test_two_rank_peer_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            obs = root/"observations"
            obs.mkdir()
            for rank in (0,1):
                record = dict(rank=rank,rows=2168,peer_positions=[[128,129,130,131]]*3,
                              peer_ids=[18473,3150,4701,22])
                p = obs/f"dense-mixed-peer-rank-{rank}.json"
                p.write_text(json.dumps(record))
            peer_history(root)
            for mutation in [dict(peer_positions=[[132,133,134,135]]*3),
                             dict(peer_positions=[[128,129,130,131]]*2+[[128,129,130,130]]),
                             dict(peer_ids=[18473,3150,4701,23]),dict(rank=True),dict(rows=2164)]:
                p.write_text(json.dumps(record | mutation))
                with self.assertRaises(ValueError):
                    peer_history(root)
            p.unlink()
            with self.assertRaises(ValueError):
                peer_history(root)
            with patch("assess_dense_run_disposition.custody_check"):
                self.assertIn("restricted", disposition(root,obs,peer_mode="historical")["checks"]["peer_history"]["reason"])

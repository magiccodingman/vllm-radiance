"""Prevent substitution unless the same sealed no-op completed."""

import json
from pathlib import Path
import tempfile
import unittest

from stage_layer5_qkvz_candidate import CANDIDATE_MARKER, NOOP_MARKER, stage
from stage_layer5_staged_candidate import digest


class QKVZCandidateStagingTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.noop = root / "ie026-a12-layer5-gdn-qkvz-noop-fixture"
        self.target = root / "ie026-a12-layer5-gdn-qkvz-candidate-fixture"
        (self.noop / "target").mkdir(parents=True)
        (self.noop / "analysis").mkdir()
        self.target.mkdir()
        (self.noop / "exit-status.txt").write_text("0\n")
        (self.noop / "restored-stream.json").write_text("{}\n")
        run, compose = (self.noop / name for name in ("run.sh", "target/compose.yml"))
        run.write_text(f"target={self.noop.name}-target\n{NOOP_MARKER}\n")
        compose.write_text(f"container_name: {self.noop.name}-target\n")
        (self.noop / "target/inputs.sha256").write_text("".join(
            f"{digest(path)}  {path}\n" for path in (run, compose)
        ))
        self.assessment = self.noop / "analysis/qkvz-noop-assessment.json"
        self.report = {"mode": "noop", "run": self.noop.name, "wires": [None] * 6,
                       "ranks": [{"rank": rank, "readbacks": [None] * 5} for rank in (0, 1)]}
        self.assessment.write_text(json.dumps(self.report))

    def test_only_candidate_marker_and_scratch_identity_change(self):
        stage(self.noop, self.target)
        data = (self.target / "run.sh").read_text()
        self.assertEqual(data, f"target={self.target.name}-target\n{CANDIDATE_MARKER}\n")
        self.assertNotIn(self.noop.name, (self.target / "target/compose.yml").read_text())

    def test_missing_rank_receipt_prevents_staging(self):
        self.report["ranks"][1]["readbacks"].pop()
        self.assessment.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "evidence is incomplete"):
            stage(self.noop, self.target)
        self.assertFalse(list(self.target.iterdir()))

    def test_failed_restoration_prevents_staging(self):
        (self.noop / "exit-status.txt").write_text("1\n")
        with self.assertRaisesRegex(ValueError, "restore cleanly"):
            stage(self.noop, self.target)
        self.assertFalse(list(self.target.iterdir()))

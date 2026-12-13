"""CPU checks for transferring only sealed inputs into the candidate arm."""

import json
from pathlib import Path
import tempfile
import unittest

from stage_layer5_staged_candidate import digest, stage


class CandidateStagingTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.noop = root / "ie026-a12-layer5-staged-noop-fixture"
        self.target = root / "ie026-a12-layer5-staged-candidate-fixture"
        (self.noop / "target").mkdir(parents=True)
        (self.noop / "analysis").mkdir()
        self.target.mkdir()
        (self.noop / "exit-status.txt").write_text("0\n")
        (self.noop / "run.sh").write_text(f"target={self.noop.name}-target\n")
        (self.noop / "target/compose.yml").write_text(
            f"container_name: {self.noop.name}-target\nRADIANCE_DIAGNOSTIC_LAYER5_STAGED: noop\n"
        )
        assessment = {"run": self.noop.name, "mode": "noop", "wires": [None] * 6,
                      "ranks": [{"rank": rank, "receipts": [None] * 6} for rank in (0, 1)]}
        (self.noop / "analysis/noop-assessment.json").write_text(json.dumps(assessment))
        (self.noop / "target/inputs.sha256").write_text("".join(
            f"{digest(path)}  {path}\n" for path in (
                self.noop / "run.sh", self.noop / "target/compose.yml"
            )
        ))

    def test_candidate_clones_only_inputs_and_reseals_mode(self):
        stage(self.noop, self.target)
        compose = (self.target / "target/compose.yml").read_text()
        self.assertIn(f"container_name: {self.target.name}-target", compose)
        self.assertIn("RADIANCE_DIAGNOSTIC_LAYER5_STAGED: candidate", compose)
        self.assertFalse((self.target / "analysis").exists())
        self.assertFalse((self.target / "exit-status.txt").exists())

    def test_mlp_candidate_preserves_the_prior_attention_mode(self):
        target = self.target.parent / "ie026-a12-layer5-mlp-candidate-fixture"
        target.mkdir()
        (self.noop / "restored-stream.json").write_text("{}")
        assessment = self.noop / "analysis/noop-assessment.json"
        result = json.loads(assessment.read_text())
        compose = self.noop / "target/compose.yml"
        compose.write_text(f"container_name: {self.noop.name}-target\n"
                           "RADIANCE_DIAGNOSTIC_LAYER5_STAGED: candidate\n"
                           "RADIANCE_DIAGNOSTIC_LAYER5_MLP_STAGED: noop\n")
        (self.noop / "target/inputs.sha256").write_text("".join(
            f"{digest(path)}  {path}\n" for path in (self.noop / "run.sh", compose)
        ))
        with self.assertRaisesRegex(ValueError, "assessment identity"):
            stage(self.noop, target, site="mlp")
        self.assertFalse(list(target.iterdir()))
        result["site"] = "mlp"
        assessment.write_text(json.dumps(result))
        stage(self.noop, target, site="mlp")
        rendered = (target / "target/compose.yml").read_text()
        self.assertIn("RADIANCE_DIAGNOSTIC_LAYER5_STAGED: candidate", rendered)
        self.assertIn("RADIANCE_DIAGNOSTIC_LAYER5_MLP_STAGED: candidate", rendered)

    def test_noncanonical_input_path_is_rejected_before_copy(self):
        source = self.noop / ".." / self.noop.name / "run.sh"
        (self.noop / "target/inputs.sha256").write_text(f"{digest(source)}  {source}\n")
        with self.assertRaisesRegex(ValueError, "source drift"):
            stage(self.noop, self.target)
        self.assertFalse(list(self.target.iterdir()))

    def test_drift_is_rejected_before_copy(self):
        (self.noop / "run.sh").write_text("changed")
        with self.assertRaisesRegex(ValueError, "source drift"):
            stage(self.noop, self.target)
        self.assertFalse(list(self.target.iterdir()))


if __name__ == "__main__":
    unittest.main()

"""Layer-six candidate admission requires a verified no-op and isolated mounts."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from stage_layer6_qkvz_noop import stage_candidate


class StageLayerSixCandidateTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        parent = Path(scratch.name)
        self.noop = parent / "layer6-noop"
        self.target = parent / "ie026-a12-layer6-qkvz-candidate-test"
        self.target.mkdir()
        for leaf in ("target", "observations"):
            (self.noop / leaf).mkdir(parents=True)
        self.report = {"run": self.noop.name, "layer": 6, "mode": "noop", "wires": [None] * 6,
                       "ranks": [{"rank": rank, "readbacks": [None] * 5,
                                  "downstream": [{"first_decoder_change_vs_control": None}
                                                 for _ in range(6)]} for rank in (0, 1)]}
        for filename, content in (
            ("exit-status.txt", "0"), ("restored-stream.json", "{}"),
            ("plan-proof.json", "{}"), ("target/inputs.sha256", ""),
            ("run.sh", f"target={self.noop.name}-target\n"),
            ("target/compose.yml",
             f"container_name: {self.noop.name}-target\n"
             f"mount: {self.noop}/observations:/radiance-observer\n"
             "RADIANCE_DIAGNOSTIC_LAYER6_QKVZ: noop\n"),
        ):
            (self.noop / filename).write_text(content)
        files = [self.noop / name for name in ("run.sh", "target/compose.yml")]
        (self.noop / "target/inputs.sha256").write_text("".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in files))

    def test_mount_and_mode_are_scoped_to_the_new_arm(self):
        (self.noop / "assessment.json").write_text(json.dumps(self.report))
        stage_candidate(self.noop, self.target)
        code = (self.target / "target/compose.yml").read_text()
        self.assertIn(f"{self.target}/observations:/radiance-observer", code)
        self.assertIn("RADIANCE_DIAGNOSTIC_LAYER6_QKVZ: candidate", code)
        self.assertNotIn(str(self.noop), code)

    def test_rejects_arithmetic_that_changed_a_noop_decoder_trace(self):
        self.report["ranks"][0]["downstream"][4]["first_decoder_change_vs_control"] = [6, "attention-output"]
        (self.noop / "assessment.json").write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "did not prove fidelity"):
            stage_candidate(self.noop, self.target)
        self.assertEqual(list(self.target.iterdir()), [])

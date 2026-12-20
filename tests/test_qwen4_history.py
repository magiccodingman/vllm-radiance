"""The declared profile determines the reference before scores are evaluated."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.bin import check_qwen4_mtp_parity as gate


def fixture(token):
    choice = dict(prompt_token_ids=[10], token_ids=[token], text=str(token), finish_reason="stop")
    response = dict(choices=[choice], usage=dict(prompt_tokens=1, completion_tokens=1))
    return b"".join((json.dumps(dict(case=k, trial=i, response=response)) + "\n").encode()
                    for k in gate.PROMPTS for i in gate.TRIALS)


class History(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(profile="invariant", mode="direct", output=root / "report",
                                    candidate=root / "candidate")
        pins = {}
        for i, name in enumerate(gate.PINS, 1):
            path = root / name
            path.write_bytes(fixture(i))
            setattr(self.args, name, path)
            pins[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        mock = patch.object(gate, "PINS", pins)
        mock.start()
        self.addCleanup(mock.stop)

    def test_no_best_score_selection(self):
        for profile, mode, expected in (("stock", "direct", 1), ("stock", "draft", 1),
                                       ("invariant", "direct", 2), ("invariant", "draft", 3)):
            for token in (1, 2, 3):
                a = self.args
                a.profile, a.mode = profile, mode
                a.candidate.write_bytes(fixture(token))
                a.output.unlink(missing_ok=True)
                self.assertEqual(gate.history(a), int(expected != token))
                result = json.loads(a.output.read_text())
                self.assertEqual(result["passed"], expected == token)
                self.assertEqual(set(result["comparisons"]), set(gate.PINS))
                self.assertEqual(result["comparisons"][result["binding"]]["matched"],
                                 12 if token == expected else 0)

    def test_corrupt_cross_reference_fails_closed(self):
        self.args.candidate.write_bytes(fixture(2))
        self.args.dec05.write_bytes(fixture(2))
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            gate.history(self.args)
        self.assertFalse(self.args.output.exists())

    def test_missing_trial(self):
        self.args.candidate.write_bytes(fixture(2).splitlines()[0])
        with self.assertRaisesRegex(ValueError, "missing cases"):
            gate.history(self.args)

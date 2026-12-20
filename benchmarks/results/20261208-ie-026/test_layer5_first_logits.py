"""CPU guards for the private first-logit comparison and request scope."""

from pathlib import Path
import tempfile
import unittest

from assess_layer5_first_logits import compare, private_bytes
from ie026_layer5_first_logits import REQUEST


class FirstLogitsTest(unittest.TestCase):
    def test_request_selection_requires_frozen_identity(self):
        request = "cmpl-ie026-a11-mixed-focal-" + "a" * 32 + "-0"
        self.assertEqual(REQUEST.fullmatch(request + "-1234abcd").group(1), "focal")
        self.assertIsNone(REQUEST.fullmatch(request + "-unexpected"))
        self.assertIsNone(REQUEST.fullmatch("cmpl-other"))

    def test_private_permissions_and_size(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "capture.raw"
            path.write_bytes(b"data")
            path.chmod(0o600)
            self.assertEqual(private_bytes(path, 4), b"data")
            with self.assertRaisesRegex(ValueError, "invalid private"):
                private_bytes(path, 3)
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "invalid private"):
                private_bytes(path, 4)

    def test_comparison_keeps_numerical_descriptor(self):
        key = ("solo-0", "focal", 0, "logits")
        a = {"dtype": "torch.float32", "words": 124160, "sha256": "a"}
        self.assertTrue(compare({key: a}, {key: a})[0]["exact"])
        self.assertFalse(compare({key: a}, {key: dict(a, sha256="b")})[0]["exact"])
        with self.assertRaisesRegex(ValueError, "descriptors"):
            compare({key: a}, {key: dict(a, words=1)})

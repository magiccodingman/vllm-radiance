"""Check reference custody and native geometry for the Qwen4 parity receipt."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/results/20261208-ie-026"
with patch.object(sys, "path", [str(EVIDENCE), *sys.path]):
    from assess_qwen4_packaged_natural import qualify_full


class NaturalGraphGateTest(unittest.TestCase):
    def setUp(self):
        self.eager = json.loads((EVIDENCE / "qwen4-certified-tp1-natural-paired.json").read_text())
        self.full = json.loads((EVIDENCE / "qwen4-certified-tp1-natural-full.json").read_text())
        self.log = "\n".join(
            "| {unpadded} | {padded} | {padding} | {mode} | {iterations} |".format(**row)
            for row in self.full["native_graph"]
        )

    def test_recorded_graph_and_rank_keys_roundtrip(self):
        result = qualify_full(self.full, self.eager, self.log)
        self.assertEqual(result["native_graph"], self.full["native_graph"])
        self.assertEqual(result["against_eager"], self.full["against_eager"])

    def test_same_prefill_count_wrong_geometry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "prefill geometries"):
            qualify_full(self.full, self.eager, self.log.replace("| 49 | 49 |", "| 50 | 50 |"))

    def test_missing_decode_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "decode steps"):
            qualify_full(self.full, self.eager, self.log.replace("| 872 |", "| 871 |"))

    def test_padded_decode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unpadded geometry"):
            qualify_full(self.full, self.eager, self.log.replace("| 1 | 1 | 0 |", "| 1 | 2 | 1 |"))

    def test_other_revision_or_rank_cannot_be_the_reference(self):
        for key, value in (("image", "other"), ("guarded_events", {"0": 48, "1": 48})):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "same image and rank/site counts"):
                    qualify_full(self.full, {**self.eager, key: value}, self.log)

    def test_changed_scores_are_visible_even_with_matching_ids(self):
        eager = deepcopy(self.eager)
        arm = eager["cases"]["transaction-retry"]["temperature_controls"]["0.6"]["arms"]["cert"]
        arm["score_sha256"] = "changed"
        outcome = qualify_full(self.full, eager, self.log)
        cell = outcome["against_eager"]["transaction-retry"]["0.6"]["cert"]
        self.assertTrue(cell["ids_exact"])
        self.assertFalse(cell["returned_logprobs_exact"])

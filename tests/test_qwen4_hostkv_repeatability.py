"""Regression cases recovered from !61 and !63 against the maintained checker."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks/bin"), *sys.path]):
    import check_qwen4_hostkv_repeatability as check
    import run_qwen4_hostkv_repeatability as runner


def receipt():
    return [
        dict(repeat=0, arm=arm, outputs=[
            dict(ids=[7], text="answer", finish="stop", cached=128) for _ in range(2)
        ], peak_request_count=2, sample_errors=[], preemptions=0,
             primer_ids=[[1], [1]], external_hits=256 if arm.startswith("host") else 0,
             load_bytes=512 if arm.startswith("host") else 0)
        for arm in check.ARMS
    ]


class RestoreTests(unittest.TestCase):
    def test_matching_invalid_outputs_are_not_a_pass(self):
        for field, value in (("ids", []), ("text", None), ("finish", None)):
            with self.subTest(field=field):
                rows = receipt()
                for wave in rows:
                    for row in wave["outputs"]:
                        row[field] = value
                self.assertFalse(check.analyze(rows)[0]["valid_controls"])

    def test_device_only_is_not_a_host_gate(self):
        rows = receipt()[:2]
        rows[1]["outputs"][0]["ids"] = [8]
        result, = check.analyze(rows, device_pair_only=True)
        self.assertTrue(result["valid_controls"])
        self.assertFalse(result["comparisons"][0]["witnesses"][0]["exact"])
        with self.assertRaisesRegex(ValueError, "Incomplete replay"):
            check.analyze(rows)
        for wave in rows:
            wave["load_bytes"] = 1
        self.assertFalse(check.analyze(rows, device_pair_only=True)[0]["valid_controls"])
        for wave in rows:
            wave["load_bytes"] = 0
            wave["outputs"][0]["cached"] = 0
        self.assertFalse(check.analyze(rows, device_pair_only=True)[0]["valid_controls"])

    def test_cross_receipt_controls_and_output_drift(self):
        other = receipt()
        other[0]["outputs"][0]["ids"] = [8]
        result, = check.compare_receipts(receipt(), other)
        self.assertTrue(result["valid_controls"])
        self.assertFalse(result["comparisons"][0]["witnesses"][0]["exact"])
        for field, value in (("primer_ids", [[2], [2]]), ("arrival_first_index", 1),
                             ("arrival_gap_ms", 1), ("cached", 256)):
            other = receipt()
            for wave in other:
                if field == "cached":
                    for row in wave["outputs"]:
                        row["cached"] = value
                    if wave["external_hits"]:
                        wave["external_hits"] = 2 * value
                else:
                    wave[field] = value
            self.assertTrue(check.analyze(other)[0]["valid_controls"])
            result, = check.compare_receipts(receipt(), other)
            self.assertFalse(result["valid_controls"], field)

    def test_live_arm_reset_and_arrival(self):
        for arm in check.ARMS:
            host = arm.startswith("host")
            reverse = arm.endswith("-b")
            metrics = [dict(external_hits=0, loads=0, preemptions=0),
                       dict(external_hits=256 if host else 0, loads=512 if host else 0, preemptions=0)]
            with (patch.object(runner, "reset") as reset,
                  patch.object(runner, "complete", return_value={"ids": [1]}),
                  patch.object(runner, "metric", side_effect=metrics),
                  patch.object(runner, "submit_pair", return_value=([{"cached": 128}] * 2, 2, [])) as pair):
                row = runner.wave(SimpleNamespace(endpoint="http://localhost"), [1],
                                  [[1, 2], [1, 3]], arm, int(reverse), 5)
            self.assertEqual([call.kwargs["external"] for call in reset.call_args_list], [True, False] if host else [True])
            self.assertEqual(len(set(pair.call_args.args[2])), 2)
            self.assertEqual(pair.call_args.args[3], int(reverse))
            self.assertEqual(row["external_hits"], metrics[1]["external_hits"])
            self.assertEqual(row["load_bytes"], metrics[1]["loads"])

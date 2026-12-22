"""CPU receipts. Real launch and score checks remain separate hardware gates."""

import csv
import json
import unittest
from pathlib import Path

from compare import mismatches
from summarize import summary

root = Path(__file__).resolve().parent


class Campaign(unittest.TestCase):
    def test_first_difference_and_short_completion(self):
        self.assertEqual(
            list(mismatches([[4, 5], [1, 2]], [[4, 6], [1]])),
            [
                dict(prompt=0, position=1, left=[5], right=[6]),
                dict(prompt=1, position=1, left=[2], right=[]),
            ],
        )
        with self.assertRaises(ValueError):
            list(mismatches([[1]], []))

    def test_invalid_receipt(self):
        for edit in [
            dict(rows=[dict(cache=1)]),
            dict(draft=1),
            dict(wall_tps=0),
            dict(ttft=float("nan")),
            dict(c=2),
            dict(trial=1),
        ]:
            wave = dict(
                c=1,
                output=128,
                input=512,
                trial=0,
                rows=[dict(cache=0)],
                draft=0,
                accepted=0,
                wall_tps=128,
                seconds=1,
                ttft=0.2,
                median_decode=160,
            )
            arm = dict(
                plan=["bf16", "i8", 0, 2048, "bench"],
                waves=[wave | edit, wave | dict(trial=1), wave | dict(trial=2)],
            )
            with self.assertRaises(ValueError):
                list(summary([arm]))

    def test_receipts(self):
        with (root / "evidence/runs.jsonl").open() as f:
            runs = list(map(json.loads, f))
        rows = list(summary(runs))
        with (root / "results.csv").open() as f:
            self.assertEqual(
                list(csv.DictReader(f)),
                [{k: str(v) for k, v in row.items()} for row in rows],
            )
        expected = {
            (m, w, n, c)
            for m in ("bf16", "fp8", "iq8r")
            for w in (0, 7)
            for n, c in [(512, i) for i in [1, 2, 4, 8, 16, 32]]
            + [(8192, 1), (8192, 4), (32768, 1)]
        }
        self.assertEqual(
            {
                (r["model"], r["width"], r["input"], r["c"])
                for r in rows
                if r["prefill"] == 2048 and not r["short_from"]
            },
            expected,
        )
        for arm in runs:
            if "check" in arm:
                self.assertEqual(arm["check"]["solo"], arm["check"]["repeat"])
                self.assertEqual(
                    arm["chat"]["choices"][0]["message"]["content"].strip(), "42"
                )
                self.assertEqual(len(arm["top"]), 8)

    def test_profiles_are_measured(self):
        import profiles

        with (root / "evidence/runs.jsonl").open() as f:
            runs = list(map(json.loads, f))
        for m in ("bf16", "fp8", "iq8r"):
            for w, variant in [(0, "target"), (7, "draft")]:
                config = profiles.load_config(m, variant)
                self.assertTrue(
                    any(
                        r["plan"][0] == m
                        and r["plan"][2] == w
                        and r["config"] == config
                        and r["completed"]
                        for r in runs
                    )
                )

    def test_audit(self):
        audit = json.loads((root / "evidence/audit.json").read_text())
        self.assertEqual(len(audit), 27)
        for r in audit:
            self.assertEqual(*r["digests"])
            self.assertEqual(r["exact"], r["position"] is None)
            if r["depth"] != 3:
                self.assertTrue(r["original"])

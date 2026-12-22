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

    def test_lora_profile_and_receipts(self):
        import profiles
        import yaml

        receipt = json.loads((root / "evidence/lora.json").read_text())
        for name in ("bf16", "iq8r", "fp8"):
            config = yaml.safe_load(profiles.load_config(name, "lora"))
            self.assertEqual(config["server"]["api-key-env"], "NB_TEST_KEY")
            target = yaml.safe_load(profiles.load_config(name, "target"))["models"][
                "nanbeige"
            ]
            self.assertEqual(
                config["models"]["nanbeige"],
                target
                | {
                    "max-loras": 1,
                    "max-lora-rank": 8,
                    "lora-target-modules": "q_proj,v_proj",
                },
            )
            data = receipt["models"][name]
            self.assertEqual(len(data["load_ms"]), 5)
            self.assertEqual(len(data["unload_ms"]), 5)
            if name == "bf16":
                continue
            self.assertEqual(len(data["waves"]), 12)
            self.assertEqual(
                {(w["model"], w["c"], w["trial"]) for w in data["waves"]},
                {
                    (m, c, i)
                    for m in ("nanbeige", "nanbeige:cr020-003")
                    for c in (1, 32)
                    for i in range(3)
                },
            )
            for w in data["waves"]:
                self.assertEqual(
                    (w["input"], w["output"], w["draft"], w["accepted"]),
                    (512, 128, 0, 0),
                )
                self.assertAlmostEqual(w["wall_tps"], 128 * w["c"] / w["seconds"])
            for mode in ("base_kl", "adapt_kl"):
                self.assertEqual(len(data[mode]), 211)
                self.assertTrue(all(0 <= k < float("inf") for k in data[mode]))

    def test_adapter_pin(self):
        import profiles
        import tempfile
        from unittest.mock import patch

        receipt = json.loads((root / "evidence/lora.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = folder / "adapter_config.json"
            config.write_text(json.dumps(receipt["config"]))
            (folder / "adapter_model.safetensors").write_bytes(b"wrong")
            with self.assertRaisesRegex(SystemExit, "weights"):
                profiles.verify_adapter(folder)
            with patch.object(
                profiles, "digest", return_value=receipt["adapter_sha256"]
            ):
                profiles.verify_adapter(folder)
                config.write_text(json.dumps(receipt["config"] | {"lora_alpha": 8}))
                with self.assertRaisesRegex(SystemExit, "config"):
                    profiles.verify_adapter(folder)

    def test_tp2_admission(self):
        import shutil
        import check_tp2_guard

        if not shutil.which("c++"):
            self.skipTest("C++20 compiler required for the source predicate")
        check_tp2_guard.verify()

    def test_tp2_research_profiles(self):
        import profiles
        import yaml

        receipt = json.loads((root / "evidence/tp2.json").read_text())
        base = yaml.safe_load(profiles.load_config("iq8r", "lora"))
        self.assertEqual(len(receipt["resources"]), 2)
        for variant, run in zip(profiles.TP2, receipt["resources"], strict=True):
            draft = variant.endswith("-draft")
            config = yaml.safe_load(profiles.load_config("iq8r", variant))
            self.assertEqual(config["server"], base["server"])
            model = base["models"]["nanbeige"] | {
                "tp": 2,
                "tp-wire": "exact",
                "max-num-seqs": 64,
                "max-num-batched-tokens": 8192,
            }
            if draft:
                model.update({"num-speculative-tokens": 7, "draft-short-from": 2})
            self.assertEqual(config["models"]["nanbeige"], model)
            self.assertEqual(model["num-speculative-tokens"], int(run["draft"]))
            self.assertEqual(
                profiles.runtime_pin(variant), receipt["instrumented_binary_sha256"]
            )
            self.assertNotEqual(
                profiles.runtime_pin(variant), profiles.runtime_pin("lora")
            )
            # Each module contributes two disjoint output slices, both with H128 input.
            expected = [
                f"model.layers.{layer}.self_attn.{module}_proj 8 2 {rank * rows} {(rank + 1) * rows} {offset} 1"
                for layer in range(22)
                for rank in (0, 1)
                for module, rows, offset in [("q", 3072, 0), ("v", 512, 3584)]
            ]
            self.assertCountEqual(expected, run["pack"])
        self.assertEqual(len(receipt["waves"]), 44)
        for wave in receipt["waves"]:
            self.assertAlmostEqual(
                float(wave["seconds"]) * float(wave["wall_tps"]),
                int(wave["clients"]) * 128,
            )
            self.assertEqual(float(wave["proposed"]) > 0, wave["draft"] == "7")

    def test_throughput(self):
        import profiles
        import yaml
        from experiments.table import summarize

        def config(variant):
            return yaml.safe_load(profiles.load_config("iq8r", variant))["models"][
                "nanbeige"
            ]

        self.assertEqual(
            config("throughput"),
            config("draft") | {"max-num-seqs": 64, "max-num-batched-tokens": 8192},
        )
        runs = root / "evidence/tuning.jsonl"
        for line in runs.read_text().splitlines():
            w = json.loads(line)
            self.assertEqual(len(w["rows"]), w["c"])
            self.assertTrue(all(row["cache"] == 0 for row in w["rows"]))
            self.assertAlmostEqual(w["wall_tps"] * w["seconds"], w["c"] * w["output"])
            self.assertLessEqual(w["accepted"], w["draft"])
        with (root / "evidence/tuning.csv").open() as f:
            self.assertEqual(
                list(csv.reader(f))[1:],
                [list(map(str, row)) for row in summarize(runs)],
            )

    def test_tuning_numerics(self):
        import math

        comparisons = json.loads((root / "evidence/tuning-kl.json").read_text())
        self.assertEqual(len(comparisons), 5)
        for item in comparisons:
            values = item["kl_nats"]
            self.assertEqual(len(values), 211)
            self.assertTrue(all(math.isfinite(v) and v >= 0 for v in values))
        self.assertEqual(comparisons[-1]["top1_matches"], 211)
        self.assertEqual(max(comparisons[-1]["kl_nats"]), 0)
        self.assertGreater(max(comparisons[-2]["kl_nats"]), 0)

"""CPU contracts for the family scheduler. No checkpoint or device required."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import family


class FamilyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = self.root / "a"
        self.b = self.root / "b"
        self.a.write_text("blk.* gptq codes=u4 tcq_code=mad calib=$CALIB\n")
        self.b.write_text(self.a.read_text().replace("u4", "u3"))
        self.opts = family.parse(
            [
                "--source",
                str(self.root / "src"),
                "--runtime",
                str(self.root / "runtime"),
                "--calibration",
                str(self.root / "cal"),
                "--cache",
                str(self.root / "cache"),
                "--gpus",
                "0,1",
                str(self.a),
                str(self.b),
            ]
        )
        for path in (self.opts.source, self.opts.calibration, self.opts.runtime):
            path.mkdir()
            (path / "data").write_bytes(b"abc")
        os.link(self.opts.calibration / "data", self.opts.calibration / "alias")
        self.calls = []
        fake = patch.object(family.subprocess, "run", side_effect=self.run_fake)
        self.addCleanup(fake.stop)
        fake.start()

    def run_fake(self, cmd, env, check):
        self.calls.append(cmd)
        out = Path(cmd[-1])
        out.write_bytes(b"RAD1\x02\0\0\0" + (248).to_bytes(8, "little") + bytes(232))
        if getattr(self, "journal", False):
            Path(str(out) + ".journal").touch()
        if getattr(self, "sim_failure", False):
            raise subprocess.CalledProcessError(1, cmd)

    def test_two_recipes_then_warm(self):
        a, b = family.build(self.opts)
        self.assertNotIn("--reuse", self.calls[0])
        self.assertIn(str(a), self.calls[1])
        self.assertNotEqual(a, b)
        self.opts.rehash = True
        self.assertEqual(family.build(self.opts), [a, b])
        self.assertEqual(len(self.calls), 2)
        self.b.write_text(self.b.read_text().replace("u3", "u5"))
        self.opts.reuse_only = True
        family.build(self.opts)
        self.assertEqual(self.calls[-1].count("--reuse"), 2)
        self.assertIn("--reuse-only", self.calls[-1])

    def test_source_calibration_and_runtime_isolation(self):
        self.opts.recipes = [self.a]
        family.build(self.opts)
        for root in [self.opts.source, self.opts.calibration, self.opts.runtime]:
            (root / "data").write_bytes(b"xyz")
            family.build(self.opts)
        self.opts.setting = ["changed"]
        family.build(self.opts)
        self.assertEqual(len(self.calls), 5)
        self.assertTrue(all("--reuse" not in c for c in self.calls))

    def test_corrupt(self):
        a, _ = family.build(self.opts)
        a.write_bytes(a.read_bytes()[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "invalid donor"):
            family.build(self.opts)

    def test_incomplete(self):
        self.journal = True
        with self.assertRaisesRegex(ValueError, "incomplete"):
            family.build(self.opts)
        self.sim_failure = True
        with self.assertRaises(subprocess.CalledProcessError):
            family.build(self.opts)
        self.assertFalse(list(self.opts.cache.rglob("*.receipt")))

    def test_fail_closed(self):
        self.opts.reuse_only = True
        with self.assertRaisesRegex(ValueError, "no verified"):
            family.build(self.opts)
        self.opts.reuse_only = False
        for value in (
            "",
            "w gptq codes=u4 tcq_code=mad calib=/other",
            self.a.read_text().strip() + " calib=$CALIB",
        ):
            self.a.write_text(value)
            with self.assertRaises(ValueError):
                family.build(self.opts)
        self.assertFalse(self.calls)

    def test_one_digest_for_hardlinks(self):
        files = family.Files({})
        files.tree(self.opts.calibration)
        self.assertEqual(len(files.index), 1)
        (self.opts.calibration / "sym").symlink_to("data")
        with self.assertRaises(ValueError):
            files.tree(self.opts.calibration)

    def test_changed_execution_policy(self):
        self.opts.recipes = [self.a]
        with patch.dict(os.environ, RAD_IQR_LANES="4"):
            family.build(self.opts)
        with patch.dict(os.environ, RAD_IQR_LANES="6"):
            family.build(self.opts)
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("--reuse", self.calls[-1])

    def test_receipt_tamper(self):
        a, _ = family.build(self.opts)
        receipt = a.with_suffix(".receipt")
        receipt.write_text(receipt.read_text().replace("u4", "u3"))
        with self.assertRaisesRegex(ValueError, "damaged receipt"):
            family.build(self.opts)

    def test_compare_all_but_compile_date(self):
        import struct

        from .compare import normalized_sha

        model = self.root / "model"

        def artifact(day, src=b"source", data=b"123"):
            strings = b"\0rad-convert Dec " + day + b" 2026 from " + src + b"\0"
            header = struct.pack(
                "<8s8Q",
                b"RAD1\x02\0\0\0",
                248 + len(strings) + len(data),
                0,
                0,
                0,
                0,
                1,
                248,
                len(strings),
            )
            model.write_bytes(header.ljust(248, b"\0") + strings + data)
            return normalized_sha(model)

        control = artifact(b"28")
        self.assertEqual(control, artifact(b"30"))
        self.assertNotEqual(control, artifact(b"28", src=b"Source"))
        self.assertNotEqual(control, artifact(b"28", data=b"124"))
        with self.assertRaises(ValueError):
            artifact(b"XX")

    def test_cpu_index_and_relocated_source(self):
        self.opts.index_only = True
        self.opts.recipes = []
        self.assertEqual(family.build(self.opts), [])
        self.assertTrue((self.opts.cache / "local-files.json").exists())
        self.assertFalse(self.calls)
        self.opts.index_only = False
        self.opts.recipes = [self.a]
        family.build(self.opts)
        self.opts.source = self.opts.source.rename(self.root / "renamed")
        family.build(self.opts)
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("--reuse", self.calls[-1])

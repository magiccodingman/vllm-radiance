"""Offline release checks. No Docker socket or hardware required."""
import copy
import json
from pathlib import Path
import unittest

from bind_profile import bind

HERE = Path(__file__).resolve().parent
RC = json.loads((HERE.parent / "ie027/candidate.json").read_text())


def manifest(name):
    rows = (HERE / name).read_text().splitlines()
    entries = {path.removeprefix("./"): digest for digest, path in map(str.split, rows)}
    if len(entries) != len(rows):
        raise ValueError("Duplicate path")
    return entries


class Package(unittest.TestCase):
    def test_layer_coverage(self):
        before = manifest("prepared.sha256")
        after = manifest("06c64520c3f4.sha256")
        files = [s.split()[3].split("/", 1)[1] for s in
                 (HERE / "runtime.patch").read_text().splitlines() if s.startswith("diff --git ")]
        self.assertEqual(len(after), 52)
        self.assertLessEqual(before.keys(), after.keys())
        self.assertCountEqual(files, [p for p in after if after[p] != before.get(p)])
        self.assertEqual(after["vllm/models/qwen4_exp/nvidia/ngram_embedding.py"],
                         json.loads((HERE.parent / "SOURCE_PROVENANCE.json").read_text())
                         ["runtime_embedding_sha256"])

    def test_only_image_changes(self):
        config = {"services": {"qwen4": {"image": RC["image"], "command": ["keep"]}}}
        meta = {"containerimage.digest": "sha256:" + "1" * 64, "image.config": {"Labels": {
            "org.opencontainers.image.revision": "head", "io.radiance.reference": RC["image"]}}}
        updated = bind(copy.deepcopy(config), meta, "head")
        service = updated["services"]["qwen4"]
        self.assertEqual(service["image"], "magiccodingman/vllm-radiance@" + meta["containerimage.digest"])
        service["image"] = RC["image"]
        self.assertEqual(updated, config)
        with self.assertRaises(ValueError):
            bind(config, meta, "other")
        with self.assertRaises(ValueError):
            bind(config, dict(meta, **{"containerimage.digest": "latest"}), "head")
        meta["image.config"]["Labels"]["io.radiance.reference"] = "other"
        with self.assertRaises(ValueError):
            bind(config, meta, "head")


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import yaml

import fixture
import prepare
import trials


class Upgrade(unittest.TestCase):
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "trial"
            trials.render(root)
            plan = json.loads((root / "plan.json").read_text())
            self.assertFalse(plan["launch"])
            self.assertEqual(len(plan["trials"]), 22)
            for name, entry in plan["trials"].items():
                data = (root / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["configuration_sha256"])
                cfg, = yaml.safe_load(data)["models"].values()
                self.assertIn(f"tp{cfg['tp']}", name)
                self.assertEqual(cfg["kv-cache-dtype"], "i8")
                self.assertEqual("max-loras" in cfg, "-slots" in name)
                if cfg["num-speculative-tokens"]:
                    self.assertEqual(cfg["draft-hybrid"], "off")
                    self.assertEqual(cfg["draft-depth"], "fixed")
                if "auto" in name:
                    self.assertEqual(entry["architecture"], "auto.so")
                    self.assertEqual(cfg["draft-short-from"], 3)
                    self.assertEqual(cfg["num-speculative-tokens"], 15)

    def test_signed_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "cards"
            with self.assertRaises(ValueError):
                fixture.from_source(Path(__file__), root)
            fixture.write_pair(dict(hidden_size=6656, vocab_size=202048, num_hidden_layers=52,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=128), root)
            def read(name):
                data = (root / name / "adapter_model.safetensors").read_bytes()
                size, = struct.unpack_from("<Q", data)
                return json.loads(data[8:8+size]), data[8+size:]
            first, a = read("plus")
            second, b = read("minus")
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)
            for key, item in first.items():
                start, end = item["data_offsets"]
                self.assertEqual(end-start, 2 * item["shape"][0] * item["shape"][1])
                mask = 128 if ".lora_B." in key else 0
                self.assertEqual(a[start:end:2], b[start:end:2])
                self.assertEqual(a[start+1:end:2], bytes(v ^ mask for v in b[start+1:end:2]))

    def test_source_drift(self):
        for text in ("", "xx"):
            with self.assertRaises(ValueError):
                prepare.replace(text, "x", "new")


class Diagnostics(unittest.TestCase):
    def test_vector_layer_range(self):
        import variants
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.gguf"
            variants.vector(path)
            blob = path.read_bytes()
            self.assertEqual(struct.unpack_from("<Q", blob, 8)[0], 51)
            self.assertIn(b"direction.51", blob)
            self.assertNotIn(b"direction.52", blob)

    def test_mixed_isolation(self):
        import review
        rows = []
        for rep in range(2):
            for name in ("", "test"):
                rows.append(dict(rep=rep, name=name, scores=[name]*3))
            for order in (["", "test"], ["test", ""]):
                rows.append(dict(order=order, mixed=order.copy()))
        self.assertEqual(review.adapters(rows)["mixed_exact"], 8)
        rows[-1]["mixed"].reverse()
        with self.assertRaisesRegex(ValueError, "mixed score mismatch"):
            review.adapters(rows)

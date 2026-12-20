"""Small fixtures for the selective Qwen4 prefetch guard."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prefetch_qwen4_weights as prefetch


class PrefetchTest(unittest.TestCase):
    def test_excludes_pure_and_mixed_engram_shards(self):
        index = json.dumps({"weight_map": {
            "backbone.a": "a.safetensors",
            "x.ngram_embedding.shard_00.weight": "b.safetensors",
            "x.ngram_embedding.shard_01.weight": "c.safetensors",
            "backbone.b": "c.safetensors",
        }}).encode()
        with self.assertRaisesRegex(ValueError, "unsupported checkpoint"):
            prefetch.eligible_shards(index)
        with patch.object(prefetch, "INDEX_SHA256", sha256(index).hexdigest()):
            self.assertEqual(prefetch.eligible_shards(index), ["a.safetensors"])

    def test_reads_only_to_byte_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard = root / "fixture.safetensors"
            shard.write_bytes(b"x" * 21)
            (root / "model.safetensors.index.json").write_bytes(b"fixture")
            residency = {str(shard): {"resident_bytes": 0, "file_bytes": 21}}
            with (patch.object(prefetch, "eligible_shards", return_value=[shard.name]),
                  patch.object(prefetch, "snapshot", return_value=residency),
                  patch.object(prefetch, "have_headroom", return_value=True),
                  patch.object(prefetch, "MAX_BYTES", 9),
                  patch.object(prefetch, "BLOCK_BYTES", 4)):
                result = prefetch.run(root, root / "stop")
            self.assertEqual(result["requested_read_bytes"], 9)
            self.assertTrue(result["capped_or_guard_stopped"])

    def test_rejects_shard_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target"
            target.write_bytes(b"x")
            (root / "model.safetensors.index.json").write_text("fixture")
            (root / "fixture.safetensors").symlink_to(target)
            with patch.object(prefetch, "eligible_shards", return_value=["fixture.safetensors"]):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    prefetch.run(root, root / "stop")


if __name__ == "__main__":
    unittest.main()

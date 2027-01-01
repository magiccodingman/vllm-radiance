import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import delta


def tensor(value):
    b = json.dumps(
        {
            "example": {
                "dtype": "U8",
                "shape": [len(value)],
                "data_offsets": [0, len(value)],
            }
        }
    ).encode()
    return struct.pack("<Q", len(b)) + b + value


@unittest.skipUnless(shutil.which("zstd"), "requires zstd")
class Compact(unittest.TestCase):
    def test_lossless(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            shard = base / "model-01.safetensors"
            shard.write_bytes(tensor(b"1234"))
            src, packed, dest = (base / n for n in ("source", "encoded", "decoded"))
            edited = tensor(b"1a34")
            src.write_bytes(edited)
            pins = (len(edited), hashlib.sha256(edited).hexdigest())
            with patch.object(
                delta, "BASE_TENSORS_SHA", hashlib.sha256(b"1234").hexdigest()
            ):
                delta.convert(base, src, packed, True, *pins)
                delta.convert(base, packed, dest, False, *pins)
                self.assertEqual(edited, dest.read_bytes())
                with self.assertRaises(FileExistsError):
                    delta.convert(base, packed, dest, False, *pins)
                dest.unlink()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    delta.convert(base, packed, dest, False, len(edited), "wrong")
                self.assertFalse(dest.exists())
                shard.write_bytes(tensor(b"5678"))
                with self.assertRaisesRegex(ValueError, "base tensor"):
                    delta.convert(base, packed, dest, False, *pins)
                self.assertFalse(dest.exists())

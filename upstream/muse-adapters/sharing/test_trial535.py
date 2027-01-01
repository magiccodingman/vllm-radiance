import tempfile
import unittest
from pathlib import Path

from sidecar import bind
from test_sidecar import fixture
from trial535 import verify


class Registry(unittest.TestCase):
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            base, donor, dest, other = [
                Path(d) / k for k in ("base", "donor", "dest", "other")
            ]
            b = fixture(base)
            s = fixture(donor, donor=True)
            h = bind(base, donor, dest, b, s)
            record = {"sha256": b, "sidecar_sha256": h}
            r = {"payload_sha256": s, "bases": {"tier": record}}
            self.assertEqual(verify(base, donor, r, other), ("tier", h))
            self.assertEqual(verify(base, other, r), ("tier", h))
            other.unlink()
            with self.assertRaisesRegex(ValueError, "wrong sidecar"):
                verify(base, donor, r)
            record["sidecar_sha256"] = None
            with self.assertRaisesRegex(ValueError, "invalid binding"):
                verify(base, donor, r, other)
            self.assertFalse(other.exists())
            record["sidecar_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "unexpected"):
                verify(base, donor, r, other)
            self.assertFalse(other.exists())
            with base.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "unknown"):
                verify(base, dest, r)

    def test_same_size_is_not_identity(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            a, b, donor, x, y = [Path(d) / k for k in "abdxy"]
            first = fixture(a)
            b.write_bytes(a.read_bytes()[:-1] + b"x")
            second = hashlib.sha256(b.read_bytes()).hexdigest()
            self.assertEqual(a.stat().st_size, b.stat().st_size)
            source = fixture(donor, donor=True)
            registry = {
                "payload_sha256": source,
                "bases": {
                    "a": {
                        "sha256": first,
                        "sidecar_sha256": bind(a, donor, x, first, source),
                    },
                    "b": {
                        "sha256": second,
                        "sidecar_sha256": bind(b, donor, y, second, source),
                    },
                },
            }
            for base, wrong in [(a, y), (b, x)]:
                with self.assertRaisesRegex(ValueError, "wrong sidecar"):
                    verify(base, wrong, registry)

    def test_registry_covers_the_qualified_controls(self):
        import json

        from trial535 import REGISTRY

        manifest = json.loads(REGISTRY.read_text())
        bases = manifest["bases"]
        controls = json.loads(
            (REGISTRY.parents[2] / "standalone-214" / "iqr-v4.json").read_text()
        )
        expected = {item["sha256"] for item in controls.values()}
        expected.add("3f5b3d8816b95a0a9de8159a41d94d4a6cec71d630cbd8c4305870f8e19c3c6e")
        self.assertEqual({row["sha256"] for row in bases.values()}, expected)
        self.assertEqual(len(bases), len(expected))
        pins = {manifest["payload_sha256"]} | {
            row["sidecar_sha256"] for row in bases.values()
        }
        self.assertEqual(len(pins), len(expected) + 1)
        for pin in pins:
            self.assertRegex(pin, r"^[a-f0-9]{64}$")

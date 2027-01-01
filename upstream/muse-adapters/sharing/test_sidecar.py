"""Synthetic RAD2 envelope tests. Payload bytes stand in for independently validated weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from struct import pack_into, unpack_from

import sidecar as sc


def fixture(path, *, donor=False, key=""):
    table = bytearray(sc.POOL)
    h = [0] * 31
    h[0] = 0x231444152
    h[7] = sc.HEADER.size
    h[2] = 1
    strings = bytearray(b"\x00museglimmer\x00")
    h[9:17] = [4096, 0, 4096, len(sc.NAMES), 12288, len(sc.NAMES), 16384, 1]
    h[21] = sc.POOL
    size = 11 if donor else 16
    pack_into("<i", table, h[15] + 48, 1)
    cursor = sc.POOL
    with path.open("wb") as f:
        for i, name in enumerate(reversed(sc.NAMES) if donor else sc.NAMES):
            rows = 3 if key == "shape" and not i else 4
            sc.ENTRY.pack_into(
                table,
                h[11] + i * sc.ENTRY.size,
                len(strings),
                0,
                0,
                0,
                2,
                rows,
                32,
                0,
                0,
                0,
                0,
                int(name.split(".")[1]),
                -1,
                0,
                1,
                i,
                cursor,
                size,
                0,
                0,
            )
            strings += name.encode() + b"\0"
            sc.PLANE.pack_into(
                table, h[13] + 16 * i, cursor, size + int(key == "bounds")
            )
            f.seek(cursor)
            f.write(bytes([i]) * size)
            cursor += 4096
        h[1] = cursor
        h[22] = cursor - h[21]
        h[8] = len(strings)
        table[h[7] : h[7] + h[8]] = strings
        sc.HEADER.pack_into(table, 0, *h)
        f.seek(0)
        f.write(table)
        f.truncate(cursor)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Binding(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base, self.edit, self.dest = [
            Path(d.name) / name for name in ("base", "edit", "dest")
        ]
        self.base_sha = fixture(self.base)

    def test_bind(self):
        sha = fixture(self.edit, donor=True)
        pin = sc.bind(self.base, self.edit, self.dest, self.base_sha, sha)
        with self.dest.open("rb") as f:
            r = sc.Container(f)
            self.assertEqual(sc.digest(f), pin)
            self.assertEqual(
                unpack_from("<Q", r.buf, r.h[9] + 16)[0], self.base.stat().st_size
            )
            for i, name in enumerate(sc.NAMES):
                w, _, ranges = r.weight(name)
                self.assertEqual(ranges, [(0, 11)])
                f.seek(w[16])
                self.assertEqual(f.read(w[17]), bytes([35 - i]) * 11)
        with self.assertRaisesRegex(ValueError, "output exists"):
            sc.bind(self.base, self.edit, self.dest, self.base_sha, sha)

    def test_rejection(self):
        sha = fixture(self.edit)
        with self.assertRaisesRegex(ValueError, "untrusted"):
            sc.bind(self.base, self.edit, self.dest, "0" * 64, sha)
        for key, error in [("shape", "incompatible"), ("bounds", "plane range")]:
            sha = fixture(self.edit, donor=True, key=key)
            with self.assertRaisesRegex(ValueError, error):
                sc.bind(self.base, self.edit, self.dest, self.base_sha, sha)
            self.assertFalse(self.dest.exists())

import io
import struct
import unittest

from radiance_iqr import Weight, fwht128, index, kv_i8, shard


class LayoutTest(unittest.TestCase):
    def test_tp(self):
        for kind in ("gate_up", "down"):
            for rank in (0, 1):
                rows, cols = shard(kind, 2, rank)
                if kind == "gate_up":
                    self.assertEqual(
                        rows,
                        (
                            (256 * rank, 256 * (rank + 1)),
                            (512 + 256 * rank, 768 + 256 * rank),
                        ),
                    )
                    self.assertEqual(cols, (0, 2048))
                else:
                    self.assertEqual(cols, (256 * rank, 256 * (rank + 1)))
                    self.assertEqual(rows, ((0, 2048),))
        with self.assertRaises(ValueError):
            shard("down", 2, 2)

    def test_short_or_invalid(self):
        with self.assertRaises(ValueError):
            index(io.BytesIO(b"RAD1"))
        w = Weight((1,), 0, ((1, 3),))
        self.assertEqual(w.read(io.BytesIO(b"1234"), 0, 1, 2), b"34")
        with self.assertRaises(EOFError):
            w.read(io.BytesIO(b"12"), 0)
        with self.assertRaises(ValueError):
            w.read(io.BytesIO(b"12345"), 0, 1, 3)

    def test_hadamard(self):
        x = [i - 64 for i in range(128)]
        self.assertEqual(fwht128(fwht128(x)), [v * 128 for v in x])

    def test_kv(self):
        self.assertEqual(kv_i8([0] * 256), (bytes(256), 0))
        data, scale = kv_i8([127, -127, 1.5, 2.5] * 64)
        self.assertEqual(scale, 1)
        self.assertEqual(struct.unpack("4b", data[:4]), (127, -127, 2, 2))
        with self.assertRaises(ValueError):
            kv_i8([float("nan")] * 256)

    def test_patch_integrity(self):
        import hashlib
        from pathlib import Path

        root = Path(__file__).resolve().parent
        verified = set()
        for line in (root / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split()
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), sha
            )
            verified.add(name)
        self.assertEqual(verified, {p.name for p in root.glob("*.patch")})

    def test_i8_page(self):
        from radiance_iqr import kv_pair

        row = kv_pair([127] * 256, [-254] * 256)
        self.assertEqual(len(row), 516)
        self.assertEqual(struct.unpack("<ee", row[512:]), (1.0, 2.0))
        self.assertEqual(row[:512], bytes([127]) * 256 + bytes([129]) * 256)


class WorkloadTest(unittest.TestCase):
    def test_delivery_chunks(self):
        from workload import summarize

        r = summarize([0.5, 0.75, 1.0], 4, 12)
        self.assertEqual(r["decode_tps"], 16)
        self.assertEqual(r["delivery_gap_ms"]["p95"], 250)
        self.assertIsNone(summarize([1.2], 2, 2)["decode_tps"])
        with self.assertRaises(ValueError):
            summarize([], 0, 0)

import io
import struct
import unittest

from rank_planes import RankPlane
from radiance_iqr import Weight, fwht128, index, kv_i8, shard


class LayoutTest(unittest.TestCase):
    def test_rank_planes(self):
        n, k = 768, 512
        size = n * k
        weight = Weight((n, k), 6, ((0, size), (size, size // 64)))
        data = (bytes(range(251)) * (size // 200))[:size + size // 64]
        for plane, stride in enumerate((k, k // 64)):
            raw = weight.read(io.BytesIO(data), plane)
            for rank in range(2):
                projection = RankPlane(weight, rank, (256, 512))
                expected = raw[rank * 128 * stride:(rank + 1) * 128 * stride]
                start = (256 + rank * 256) * stride
                expected += raw[start:start + 256 * stride]
                self.assertEqual(projection.read(io.BytesIO(data), plane), expected)
            parts = [RankPlane(weight, i).read(io.BytesIO(data), plane) for i in range(2)]
            half = stride // 2
            self.assertEqual(
                b"".join(part[j:j + half] for j in range(0, len(parts[0]), half)
                         for part in parts), raw
            )
        with self.assertRaises(ValueError):
            RankPlane(weight, 0, (128, 640))
        with self.assertRaises(ValueError):
            RankPlane(weight, 2)
        with self.assertRaises(EOFError):
            RankPlane(weight, 1).read(io.BytesIO(data[:-1]), 1)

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


class GraphWindowTest(unittest.TestCase):
    def test_boundary(self):
        from graph_window import pick

        class Bounds(list):
            def __getitem__(self, key):
                return Bounds(super().__getitem__(key))

            def min(self):
                return min(self)

            def max(self):
                return max(self)

        self.assertTrue(pick(Bounds([4, 16384, 20000]), 2))
        for bounds, count in [
            ([16385, 1], 2),
            ([1, 16385], 2),
            ([0], 1),
            ([-1], 1),
            ([1], 2),
            ([], 0),
        ]:
            self.assertFalse(pick(Bounds(bounds), count))
        self.assertFalse(pick(None, 1))

    def test_graph_restore_on_failure(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from graph_window import replay

        manager = SimpleNamespace(graphs={}, short_graphs={}, short_selected=True)
        original = manager.graphs

        def fail(desc):
            self.assertIs(manager.graphs, manager.short_graphs)
            raise RuntimeError("simulated failure")

        manager.run_fullgraph = fail
        batch = SimpleNamespace(seq_lens_cpu_upper_bound=None, num_reqs=1)
        with (
            patch("graph_window.pick", return_value=True),
            self.assertRaisesRegex(RuntimeError, "simulated failure"),
        ):
            replay(manager, None, batch)
        self.assertIs(manager.graphs, original)

    def test_readonly_limit_and_distinct_graphs(self):
        from types import SimpleNamespace

        from graph_window import capture

        class State:
            model_config = SimpleNamespace(max_model_len=262144)

            @property
            def max_model_len(self):
                return self.model_config.max_model_len

        state = State()
        manager = SimpleNamespace(graphs={}, ubatch_runner=None)

        def save(model, context):
            manager.graphs["d"] = context.max_model_len

        manager.capture = save
        capture(manager, None, state)
        self.assertEqual(manager.short_graphs["d"], 16384)
        self.assertEqual(manager.graphs["d"], 262144)
        self.assertEqual(state.max_model_len, 262144)

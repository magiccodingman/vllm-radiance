import math
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from allocate import select
from comparison import allocation, load, recipes, replay_selection
from compose import donor_set, relocate
from grids import VOCAB, decode, e4m3, encoding


class Contracts(unittest.TestCase):
    def test_comparison_donors(self):
        class Stub:
            def __init__(self, size):
                self.items = {"blk.0": [0] * 4 + [size] * 10}

        base, extra = Stub(8), Stub(8)
        keys = {"blk.0", *VOCAB}

        def opened(mapping, chosen=frozenset()):
            return donor_set(base, base, base, keys, chosen, mapping)

        self.assertEqual(opened({"blk.0": extra}), {base, extra})
        for key in (*VOCAB, "unknown"):
            with self.assertRaises(ValueError):
                opened({key: extra})
        with self.assertRaises(ValueError):
            opened({"blk.0": extra}, {"blk.0"})
        with self.assertRaises(ValueError):
            opened({"blk.0": Stub(7)})

    def test_frozen_recipes(self):
        pinned = dict(recipes())
        self.assertEqual(len(pinned), 7)
        for tag in load("allocation"):
            base, chosen = allocation(tag)
            self.assertTrue({base, *chosen.values()} <= pinned.keys())
            self.assertEqual(len(chosen), 364)
            self.assertEqual(replay_selection(tag), load("quality")[tag]["bytes"])
        results = load("quality")
        self.assertEqual(len({v["token_sha"] for v in results.values()}), 1)
        for row in results.values():
            for value in row["metrics"].values():
                self.assertEqual(value["n"], 65536)

    @unittest.skipUnless(shutil.which("g++"), "run the C++ fixture on a build host")
    def test_partition(self):
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "partition"
            src = Path(__file__).with_name("test_partition.cpp")
            subprocess.run(
                ["g++", "-std=c++17", "-Wall", "-Werror", src, "-o", binary], check=True
            )
            subprocess.run([binary], check=True)

    def test_stacked_runs(self):
        # Tokens on either side of the old rank split share predecessor state.
        # A rebased slice recovers that state only at a whole-run boundary.
        width = 19968
        for rows in (128, 256, 512):
            for cut in (9984, 10240):
                for part in (0, width):

                    def prev(x, start, rows=rows):
                        return x - 1 if (x - start) % rows else x + rows - 1

                    self.assertEqual(
                        prev(part + cut, part) == prev(part + cut, part + cut),
                        cut % rows == 0,
                    )
            self.assertEqual(width % rows, 0)
        self.assertEqual(10240 % 128, 0)
        self.assertEqual(width - 10240, 9728)

    def test_trained_grids(self):
        raw = np.array([[16 * i + i for i in range(16)]], dtype="u1")
        w = decode(
            "NVFP4", raw, np.array([[56, 64]], dtype="u1"), np.array([0.5], dtype="f4")
        )
        expected = np.array(
            [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            dtype="f4",
        )
        np.testing.assert_array_equal(w[0], (expected.view("u4") >> 16).repeat(2))
        asymmetric = np.full((1, 128), 0xF0, "u1")
        w = decode("INT4", asymmetric, np.array([[2]], "f2"), np.array([[-0.25]], "f2"))
        self.assertEqual(list(w[0, :2]), [0xBF00, 0x41EC])
        with self.assertRaises(ValueError):
            decode("NVFP4", raw[:, :7], np.array([[56]], "u1"), np.array([1.0], "f4"))
        np.testing.assert_array_equal(
            e4m3(np.array([1, 7, 8, 126], "u1")), [1 / 512, 7 / 512, 1 / 64, 448]
        )
        for bad in [127, 128, 255]:
            with self.assertRaises(ValueError):
                e4m3(np.array([bad], "u1"))

    def test_global_scale_is_replicated(self):
        enc = encoding("NVFP4")
        self.assertEqual(len(enc), 568)
        self.assertEqual(
            struct.unpack_from("<II4q", enc, 56 + 128 + 24), (1, 0, 0, 0, 0, 0)
        )

    def test_offsets(self):
        section = bytearray(150)
        struct.pack_into("<5Q", section, 16, 1128, 0, 1130, 1132, 1134)
        self.assertEqual(relocate(relocate(section, 1000, 2000), 2000, 1000), section)
        with self.assertRaises(AssertionError):
            relocate(section, 2000, 1000)

    def test_error_saved_per_byte(self):
        gains = {"a": 3, "b": 2, "c": -1}
        costs = {"a": 5, "b": 2, "c": 1}
        self.assertEqual(select(gains, costs, 6), ["b"])
        self.assertEqual(select(gains, costs, 6, 0), ["a"])
        for v in [math.nan, math.inf]:
            with self.assertRaises(ValueError):
                select({"x": v}, {"x": 1}, 1)

    def test_wave_validation(self):
        import json

        from compare import distances, load, schedule

        self.assertEqual(distances([[0, 1], [1, 2]], [[0, 1], [1, 3]]), [None, 1])
        with tempfile.TemporaryDirectory() as path:
            out = Path(path) / "result"
            out.mkdir()
            waves = [
                {
                    "size": s,
                    "context": c,
                    "count": n,
                    "reverse": bool(rev),
                    "elapsed": 1,
                    "counters": {"draft_tokens": 1, "draft_accepted": 1},
                    "ids": [[42] * n for _ in range(s)],
                }
                for s, c, n, *rev in schedule
            ]

            def check():
                (out / "waves.jsonl").write_text(chr(10).join(map(json.dumps, waves)))
                return load(Path(path))

            self.assertEqual(check(), waves)
            waves[7]["reverse"] = False
            with self.assertRaises(ValueError):
                check()
            waves[7]["reverse"] = True
            waves[0]["counters"]["draft_accepted"] = 2
            with self.assertRaises(ValueError):
                check()

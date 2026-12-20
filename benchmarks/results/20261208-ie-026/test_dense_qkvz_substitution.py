"""CPU controls for sealed rank, wave, full output and mutation boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import sys
import dense_qkvz_substitution as sub


class Frame:
    is_cuda = True
    dtype = "bf16"
    device = "device"

    def __init__(self, shape, digest):
        self.shape, self.digest = shape, digest
        self.peer = SimpleNamespace(digest="peer-bytes")
        self.focal = SimpleNamespace(digest="old-focal")

        def copy(result):
            self.focal.digest = result.digest
            self.digest = "new-packed-" + result.digest

        self.focal.copy_ = copy

    def __getitem__(self, key):
        return self.peer if key.start is None else self.focal

    def is_contiguous(self):
        return True


class DenseSubstitutionTests(unittest.TestCase):
    def test_frozen_oracles_and_both_loaded_shards(self):
        root = Path(__file__).parent
        ref = json.loads((root / "a12-layer2-qkvz-dense-cpu.json").read_bytes())[
            "ranks"
        ]
        capture = json.loads(
            (root / "a12-dense-qkvz-capture-receipt.json").read_bytes()
        )
        for rank in (0, 1):
            cert = ref[str(rank)]
            self.assertEqual(
                (cert["K"], cert["columns"], cert["rows"], cert["words"]),
                (2048, 6144, 2164, 2164 * 6144),
            )
            self.assertEqual(
                (cert["dense_focal_sha256"], cert["weight_sha256"]),
                (sub.CANONICAL[rank], sub.WEIGHT[rank]),
            )
            arm = {
                "mode": "apply",
                "reference": list(sub.CANONICAL),
                "expires_unix": 999,
            }
            for wave, rows in enumerate(sub.ROWS):
                obs = (
                    capture["operand_digests"][str(rank)][wave],
                    cert["weight_sha256"],
                    capture["packed_qkvz_stock_output_digests"][str(rank)][wave],
                )
                self.assertEqual(
                    sub.admit(arm, rank, wave, rows, rows - 2164, obs, 998),
                    "bypass" if wave == 3 else "apply",
                )
                for bad in (
                    ("r", *obs[1:]),
                    (obs[0], sub.WEIGHT[1 - rank], obs[2]),
                    (*obs[:2], "wrong"),
                ):
                    with self.assertRaisesRegex(ValueError, "stock output mismatch"):
                        sub.admit(arm, rank, wave, rows, rows - 2164, bad, 998)
                with self.assertRaisesRegex(ValueError, "expired"):
                    sub.admit(arm, rank, wave, rows, rows - 2164, obs, 999)
                with self.assertRaisesRegex(ValueError, "placement"):
                    sub.admit(arm, rank, wave, rows, rows - 2163, obs, 998)

    def test_mutation_is_focal_only_and_only_after_certification(self):
        for rank, wave, arm, wrong in (
            (0, 4, "noop", False),
            (1, 4, "apply", False),
            (1, 3, "apply", False),
            (0, 1, "apply", True),
        ):
            with (
                self.subTest(rank=rank, wave=wave, arm=arm, wrong=wrong),
                TemporaryDirectory() as d,
            ):
                root = Path(d)
                (root / sub.MARKER).write_text(
                    json.dumps(
                        {
                            "mode": arm,
                            "reference": list(sub.CANONICAL),
                            "expires_unix": 500,
                        }
                    )
                )
                rows = sub.ROWS[wave]
                i = (2164, 2168, 2292).index(rows)
                native = Frame((rows, 6144), sub.STOCK[rank][i])
                inputs = Frame((rows, 2048), sub.INPUT[i])
                w = Frame((6144, 2048), sub.WEIGHT[rank])
                result = Mock(digest="wrong" if wrong else sub.CANONICAL[rank])
                compute = Mock(return_value=(result, 42))
                torch = SimpleNamespace(
                    cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
                    distributed=SimpleNamespace(
                        get_rank=lambda: rank, get_world_size=lambda: 2
                    ),
                    bfloat16="bf16",
                )
                with (
                    patch.dict(sys.modules, torch=torch),
                    patch.object(sub, "_seen", wave),
                    patch.object(sub, "_sealed_arm", None),
                    patch.object(sub.time, "time", return_value=300),
                    patch.object(sub, "fingerprint", side_effect=lambda t: t.digest),
                    patch.object(sub, "compute", compute),
                ):
                    args = (
                        "model.layers.2.linear_attn",
                        inputs,
                        native,
                        w,
                        (root, rows, None, None, rows - 2164, 2),
                        wave,
                    )
                    if wrong:
                        with self.assertRaisesRegex(ValueError, "CPU oracle"):
                            sub.apply(*args)
                        self.assertEqual(native.focal.digest, "old-focal")
                        self.assertFalse(list(root.glob("*-wave*.json")))
                        continue
                    sub.apply(*args)
                    ev = json.loads(next(root.glob("*-wave*.json")).read_text())
                    self.assertEqual(ev["peer_sha256"], "peer-bytes")
                    expected = arm if wave != 3 else "bypass"
                    self.assertEqual(ev["mode"], expected)
                    self.assertEqual(
                        native.focal.digest,
                        sub.CANONICAL[rank] if expected == "apply" else "old-focal",
                    )
                    self.assertEqual(compute.call_count, int(wave != 3))

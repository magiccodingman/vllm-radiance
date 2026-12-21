"""Tiny CPU-only regression checks for the packed text adapter in its serving image."""

import json
import unittest
from pathlib import Path

import torch

from meta_muse import pieces
from packed import decode, linear


class ReferenceTests(unittest.TestCase):
    def test_fp4(self):
        u = torch.arange(8, dtype=torch.uint8)
        codes = (2 * u + (2 * u + 1) * 16).view(1, -1)
        actual = decode(codes, torch.tensor([[2.0]]), None)
        self.assertEqual(
            actual.tolist(), [[0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]]
        )

    def test_fractional(self):
        codes = torch.full((1, 256), 0xA3, dtype=torch.uint8)
        actual = decode(codes, torch.tensor([[0.5, 2.0]]), torch.tensor([[-2.5, -3.5]]))
        self.assertEqual(actual[0, :2].tolist(), [0.25, 3.75])
        self.assertEqual(actual[0, 256:258].tolist(), [-1, 13])

    def test_metadata(self):
        with self.assertRaises(ValueError):
            linear(
                torch.zeros(1, 256, dtype=torch.bfloat16),
                torch.zeros(32, 128, dtype=torch.uint8),
                torch.zeros(32, 8),
                None,
            )
        self.assertEqual(pieces("x.qkv_proj"), ["x.q_proj", "x.k_proj", "x.v_proj"])
        self.assertEqual(pieces("x.gate_up_proj"), ["x.gate_proj", "x.up_proj"])

    def test_manifest(self):
        pins = json.loads(Path(__file__).with_name("pins.json").read_text())
        self.assertEqual(len({p["sha"] for p in pins}), 4)
        for p in pins:
            self.assertTrue(
                any(f["rfilename"].endswith(".safetensors") for f in p["siblings"])
            )
            for f in p["siblings"]:
                self.assertTrue(f.get("blobId") or f.get("lfs", {}).get("sha256"))


if __name__ == "__main__":
    unittest.main()

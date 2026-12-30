"""Small CPU checks. No network, model access or accelerator required."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare import fp4
from summary import report


class Screen(unittest.TestCase):
    def test_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            w = p / "4.up_proj.weight"
            w.write_bytes(bytes.fromhex("1032547698badcfe") * 2)
            (p / (w.name + "_scale")).write_bytes(bytes([0x38, 1]))
            np.array([0.5], dtype="<f4").tofile(p / (w.name + "_scale_2"))
            values = np.array(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
            )
            np.testing.assert_array_equal(
                fp4(p, 4, "up", 1, 32)[0], np.r_[values / 2, values / 1024]
            )
            (p / (w.name + "_scale")).write_bytes(bytes([127, 1]))
            with self.assertRaises(AssertionError):
                fp4(p, 4, "up", 1, 32)

    def test_evidence(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report(Path(__file__).with_name("panel.json"))
        self.assertIn(
            "u4-1.12 w4nl-0 bf 3.752 8.793 6.624 9.884 9.884 10", out.getvalue()
        )
        self.assertIn(
            "u4-1.12 u4-1.12 qad 3.757 6.950 5.238 8.308 18.171 10", out.getvalue()
        )


if __name__ == "__main__":
    unittest.main()

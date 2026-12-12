import ast
from pathlib import Path
import unittest

from stage_dense_qkvz_retention import prepare, REQUIRED, ROWS


class Retention(unittest.TestCase):
    def test_budget(self):
        inputs = sum(m * 2048 * 2 for m in ROWS)
        outputs = sum(m * 6144 * 2 for m in ROWS)
        self.assertEqual(REQUIRED, 2 * (inputs + outputs + 6144 * 2048 * 2))

    def test_staged_and_duplicate(self):
        source = Path(__file__).with_name("ie026_qwen4_prefill_boundary.py").read_text()
        staged = prepare(source)
        ast.parse(staged)
        self.assertIn("dense_capture and stage", staged)
        self.assertIn("max_bytes=2292 * 6144 * 2", staged)
        with self.assertRaises(ValueError):
            prepare(staged)
        with self.assertRaises(ValueError):
            prepare(source + source)

"""Verify the startup correction preserves non-BF16 capability resolution."""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "upstream/vllm-qwen4-engram/install-bf16-trace-safe-matmul.py"
patch = runpy.run_path(str(SCRIPT))["patch"]
SOURCE = '''def matmul_persistent(dtype):
    if not _BLOCK_SIZES_RESOLVED:
        _resolve_block_sizes()
    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
    }
    return configs

def other():
    if not _BLOCK_SIZES_RESOLVED:
        _resolve_block_sizes()
'''


class TraceSafeMatmulTest(unittest.TestCase):
    def test_only_non_bf16_resolves_device_tile_sizes(self):
        calls = []
        scope = dict(torch=SimpleNamespace(bfloat16="bf16"), _BLOCK_SIZES_RESOLVED=False,
                     _resolve_block_sizes=lambda: calls.append(True))
        exec(patch(SOURCE), scope)
        result = scope["matmul_persistent"]("bf16")
        self.assertEqual(result["bf16"]["BLOCK_SIZE_N"], 128)
        self.assertEqual(calls, [])
        for dtype in ("fp16", "fp32"):
            scope["matmul_persistent"](dtype)
        self.assertEqual(calls, [True, True])
        scope["_BLOCK_SIZES_RESOLVED"] = True
        scope["matmul_persistent"]("fp16")
        self.assertEqual(calls, [True, True])

    def test_other_callers_are_unchanged(self):
        self.assertEqual(ast.dump(ast.parse(SOURCE).body[1]),
                         ast.dump(ast.parse(patch(SOURCE)).body[1]))

    def test_changed_tile_anchor_stops_install(self):
        with self.assertRaisesRegex(ValueError, "tile configuration changed"):
            patch(SOURCE.replace('"BLOCK_SIZE_N": 128', '"BLOCK_SIZE_N": 256'))

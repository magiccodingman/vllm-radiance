"""Avoid resolving non-BF16 tile sizes while tracing BF16 persistent matmul."""

import ast
from pathlib import Path
import sys


def patch(source):
    module = ast.parse(source)
    functions = [node for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name == "matmul_persistent"]
    if len(functions) != 1:
        raise ValueError("Expected one persistent matmul implementation")
    lines = source.splitlines(keepends=True)
    lo, hi = functions[0].lineno - 1, functions[0].end_lineno
    body = "".join(lines[lo:hi])
    anchor = ("    if not _BLOCK_SIZES_RESOLVED:\n"
              "        _resolve_block_sizes()\n"
              "    configs = {\n"
              "        torch.bfloat16: {\n"
              '            "BLOCK_SIZE_M": 128,\n'
              '            "BLOCK_SIZE_N": 128,\n'
              '            "BLOCK_SIZE_K": 64,\n'
              '            "GROUP_SIZE_M": 8,\n'
              '            "num_stages": 3,\n'
              '            "num_warps": 8,\n'
              "        },\n")
    if body.count(anchor) != 1:
        raise ValueError("Persistent BF16 tile configuration changed")
    # The resolver only changes floating-point tile settings for FP16/FP32.
    # Leave their original lazy resolution and device handling in place.
    body = body.replace(anchor, anchor.replace(
        "if not _BLOCK_SIZES_RESOLVED:", "if dtype != torch.bfloat16 and not _BLOCK_SIZES_RESOLVED:"
    ), 1)
    return "".join(lines[:lo]) + body + "".join(lines[hi:])


if __name__ == "__main__":
    target = Path(sys.argv[1]) / "vllm/model_executor/determinism/batch_invariant.py"
    updated = patch(target.read_text())
    compile(updated, str(target), "exec")
    target.write_text(updated)

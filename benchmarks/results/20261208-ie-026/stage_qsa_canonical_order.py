#!/usr/bin/env python3
"""Mount a descriptor-scoped canonical QSA ordering experiment."""

import argparse
from pathlib import Path
from stage_qsa_focal_selection import replace_once

ANCHOR = """        expand_qsa_block_indices_cuda(
            blocks,
"""
HOOK = """        from .radiance_qsa_canonical_order import canonicalize

        canonicalize(
            observer_prefix, has_prefill, rows, max_seq_len, page_table,
            token_to_req, query_positions, visible_blocks, blocks, row_start,
            row_end, token_topk, compress_ratio, logits,
        )
"""
FLAG_ANCHOR = 'from os import getenv as _radiance_getenv\n'
GRAPH_FLAG = """_RADIANCE_QSA_DEVICE_ORDER = _radiance_getenv("RADIANCE_QSA_RESEARCH_DEVICE_ORDER") == "1"
_RADIANCE_QSA_GROUPED_PREFILL = _radiance_getenv("RADIANCE_QSA_RESEARCH_GROUPED_PREFILL") == "1"
"""
DEVICE_HOOK = """        if _RADIANCE_QSA_DEVICE_ORDER and not has_prefill and (token_topk, compress_ratio) == (2048, 4):
            from .radiance_qsa_canonical_order import ordered_competitive_blocks

            blocks.copy_(ordered_competitive_blocks(blocks, visible_blocks))
        if _RADIANCE_QSA_GROUPED_PREFILL and has_prefill and (token_topk, compress_ratio) == (2048, 4):
            from .radiance_qsa_canonical_order import canonical_competitive_prefill

            blocks.copy_(canonical_competitive_prefill(blocks, visible_blocks, logits))
"""


def stage(text, device_order=False):
    hook = HOOK
    if device_order:
        text = replace_once(text, FLAG_ANCHOR, FLAG_ANCHOR + "\n" + GRAPH_FLAG)
        hook += DEVICE_HOOK
    return replace_once(text, ANCHOR, hook + ANCHOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focal_ops", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device-order", action="store_true")
    args = parser.parse_args()
    text = stage(args.focal_ops.read_text(), args.device_order)
    compile(text, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()

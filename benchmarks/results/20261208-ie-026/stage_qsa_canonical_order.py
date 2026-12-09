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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("focal_ops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = replace_once(args.focal_ops.read_text(), ANCHOR, HOOK + ANCHOR)
    compile(text, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()

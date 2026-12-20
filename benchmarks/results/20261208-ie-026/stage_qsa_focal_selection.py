#!/usr/bin/env python3
"""Stage the A11 read-only QSA score and selection evidence hook."""

import argparse
import hashlib
from pathlib import Path

INDEXER = "938c24370ebb80ba2ebe2e160b3ef0d45ac3eb0485ce1920e4b7b0c20a31687e"
OPS = "9c446db0ffaca7e4cace86c53f8cf2e21469ad5dc429ddeeef105345bc760343"


def source(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"source digest changed: {path.name}")
    return payload.decode()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("QSA observation anchor moved")
    return text.replace(before, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexer", type=Path)
    parser.add_argument("ops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    indexer = source(args.indexer, INDEXER)
    indexer = replace_once(
        indexer, "            has_prefill=metadata.num_prefills > 0,\n",
        "            has_prefill=metadata.num_prefills > 0, observer_prefix=self.prefix,\n",
    )
    ops = source(args.ops, OPS)
    ops = replace_once(
        ops, '    has_prefill: bool = False,\n) -> torch.Tensor:\n    """Score, select',
        '    has_prefill: bool = False,\n    observer_prefix: str = "",\n) -> torch.Tensor:\n    """Score, select',
    )
    anchor = "        expand_qsa_block_indices_cuda(\n            blocks,\n"
    ops = replace_once(ops, anchor, """        from .radiance_qsa_focal_observer import observe
        observe(
            observer_prefix, has_prefill, q, k_cache, page_table, token_to_req,
            query_positions, sequence_lengths, row_start, row_end, logits,
            visible_blocks, blocks, token_topk, compress_ratio,
        )
""" + anchor)
    for name, text in (("qsa_indexer.py", indexer), ("qsa.py", ops)):
        out = args.output / name
        compile(text, str(out), "exec")
        with out.open("x") as f:
            f.write(text)


if __name__ == "__main__":
    main()

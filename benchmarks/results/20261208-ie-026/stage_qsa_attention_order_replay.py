#!/usr/bin/env python3
"""Stage a read-only QSA attention permutation replay on the pinned AMD path."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "d035b321ae01586d999b4e65b265560bf90d0c2c019383badc69385638ead928"
ANCHOR = """            output[:num_tokens],
        )
        return output
"""
HOOK = """        from .radiance_qsa_attention_order_replay import replay

        replay(
            layer, qsa_sparse_paged_attention, query[:num_tokens], key_cache,
            value_cache, logical_indices, attn_metadata.block_table,
            token_to_req, output[:num_tokens],
        )
        return output
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = args.source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("AMD QSA attention source digest changed")
    text = payload.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("AMD QSA attention replay anchor moved")
    text = text.replace(ANCHOR, ANCHOR.removesuffix("        return output\n") + HOOK)
    compile(text, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()

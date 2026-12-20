#!/usr/bin/env python3
"""Stage passive allocator events against the pinned AMD BlockPool source."""

import argparse
import hashlib
from pathlib import Path

BLOCK_POOL_SHA256 = "fd651362e8fb255b977970c403b211127fac89bddf06ddf86de7a4f92cc05b10"
HOOKS = {
    "        return cached_blocks\n": (
        "        from vllm.v1.core.radiance_allocator_observer import lookup\n"
        "        lookup(self, block_hash, kv_cache_group_ids, cached_blocks)\n"
    ),
    "        return ret\n": (
        "        from vllm.v1.core.radiance_allocator_observer import allocated\n"
        "        allocated(self, ret)\n"
    ),
    "        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)\n": (
        "        from vllm.v1.core.radiance_allocator_observer import associate\n"
        "        associate(self, block, block_hash_with_group_id, num_tokens)\n"
    ),
}


def stage(blob):
    if hashlib.sha256(blob).hexdigest() != BLOCK_POOL_SHA256:
        raise ValueError("installed block pool source digest changed")
    text = blob.decode()
    for anchor, hook in HOOKS.items():
        if text.count(anchor) != 1:
            raise ValueError("allocator observation anchor moved")
        if anchor.startswith("        return"):
            text = text.replace(anchor, hook + anchor)
        else:
            text = text.replace(anchor, anchor + hook)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = stage(args.source.read_bytes())
    compile(text, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()

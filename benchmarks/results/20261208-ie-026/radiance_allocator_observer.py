"""Private event trace for allocation lifetimes and cache hash associations."""

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

_EVENT = 0
_LIMIT = 512


def _sink():
    path = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not path:
        return None
    root = Path(path)
    return root if (root / "allocator-enabled").is_file() else None


def _digest(raw):
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("allocator observation requires a run-local 32-byte key")
    return hmac.new(key, bytes(raw), hashlib.sha256).hexdigest()


def _record(root, pool, event, **fields):
    global _EVENT
    if _EVENT > _LIMIT:
        return
    if _EVENT == _LIMIT:
        event, fields = "truncated", {}
    result = dict(event=event, seq=_EVENT, clock_ns=time.monotonic_ns(), pool=id(pool), **fields)
    with (root / f"allocator-{os.getpid()}-{_EVENT:04}.json").open("x") as f:
        json.dump(result, f, sort_keys=True)
        f.write("\n")
    _EVENT += 1


def allocated(pool, blocks):
    root = _sink()
    if root is not None:
        _record(root, pool, "allocated", blocks=[block.block_id for block in blocks])


def lookup(pool, block_hash, groups, blocks):
    root = _sink()
    if root is not None:
        _record(root, pool, "prefix_lookup_hit", prefix=_digest(block_hash),
                block_by_group=dict(zip(groups, (block.block_id for block in blocks))))


def associate(pool, block, group_hash, num_tokens):
    root = _sink()
    if root is not None:
        _record(root, pool, "hash_association", block=block.block_id,
                group_hash=_digest(group_hash), num_tokens=num_tokens)

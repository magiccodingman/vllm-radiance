"""Bounded host-metadata capture for a fixed-width diagnostic run."""

import hashlib
import hmac
import json
import os
from pathlib import Path

_COUNTER = 0
_LIMIT = 32


def make_record(batch, proposed, graph_mode, adaptive, key):
    owners = list(batch.req_ids)
    n = len(owners)
    record = {
        "graph_mode": graph_mode,
        "real_rows": int(batch.num_tokens),
        "padded_rows": int(batch.num_tokens_after_padding),
        "owners": [hmac.new(key, owner.encode(), hashlib.sha256).hexdigest() for owner in owners],
        "proposed_drafts": [len(proposed.get(owner, ())) for owner in owners],
        "computed_tokens_host": [int(x) for x in batch.num_computed_tokens_np[:n]],
    }
    if adaptive or batch.num_admitted_draft_tokens is not None:
        record["status"] = "unsupported_device_reallocation"
        return record
    record["status"] = "host_fixed_width"
    record["query_starts"] = [int(x) for x in batch.query_start_loc_np[:n + 1]]
    record["logit_offsets"] = [int(x) for x in batch.cu_num_logits_np[:n + 1]]
    return record


def observe(batch, proposed, graph_mode, adaptive):
    global _COUNTER
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root or not proposed or _COUNTER >= _LIMIT:
        return
    if not (Path(root) / "enabled").is_file():
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    rank = dist.get_rank()
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    record.update(rank=rank, step=_COUNTER)
    with (Path(root) / f"rank-{rank}-step-{_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNTER += 1

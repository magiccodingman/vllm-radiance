"""Bounded host-metadata capture for a fixed-width diagnostic run."""

import hashlib
import hmac
import json
import os
import time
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


_STATE_COUNTER = 0
_STATE_LIMIT = 8


def observe_state(model_state, batch, proposed, graph_mode, adaptive, block_tables):
    """Record actual pre-copy indices. Synchronizes only under a private marker."""
    global _STATE_COUNTER
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if (not root or not proposed or _STATE_COUNTER >= _STATE_LIMIT
            or not (Path(root) / "state-enabled").is_file()):
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    record.update(rank=dist.get_rank(), step=_STATE_COUNTER, clock_ns=time.monotonic_ns())
    if not getattr(model_state, "prefix_caching", False):
        record["state_status"] = "prefix_caching_inactive"
    elif record["status"] != "host_fixed_width" or not 1 <= batch.num_reqs <= 2:
        record["state_status"] = "unsupported_descriptor"
    else:
        idx = batch.idx_mapping[:batch.num_reqs]
        source = model_state._mamba_src_col_gpu.index_select(0, idx).tolist()
        destination = model_state._mamba_state_idx_gpu.index_select(0, idx).tolist()
        offset = model_state._mamba_src_off_gpu.index_select(0, idx).tolist()
        accepted = model_state.num_accepted_tokens_gpu.index_select(0, idx).tolist()
        slots = idx.tolist()
        rows = []
        for group in model_state._mamba_ctx.mamba_group_ids:
            table = block_tables.block_tables[group].gpu
            for slot, src, dst in zip(slots, source, destination):
                if not 0 <= slot < table.shape[0] or not (
                    -1 <= src < table.shape[1] and 0 <= dst < table.shape[1]
                ):
                    raise ValueError("state pre-copy index outside the recorded table")
            for slot, src, dst in zip(slots, source, destination):
                rows.append({
                    "group": int(group),
                    "source_block": None if src < 0 else int(table[slot, src].item()),
                    "destination_block": int(table[slot, dst].item()),
                })
        record.update(
            state_status="synchronized_precopy_indices",
            source_columns=source, destination_columns=destination,
            source_token_offsets=offset, accepted_after_precopy=accepted,
            blocks=rows,
        )
    with (Path(root) / f"state-rank-{record['rank']}-step-{_STATE_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _STATE_COUNTER += 1


_PREFILL_COUNTER = 0
_PREFILL_LIMIT = 32


def observe_prefill(batch, graph_mode):
    """Save host-known prompt chunks before dispatch, with no tensor copy."""
    global _PREFILL_COUNTER
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if (not root or not batch.has_prefill or _PREFILL_COUNTER >= _PREFILL_LIMIT
            or not (Path(root) / "prefill-enabled").is_file()):
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("prefill observation requires a run-local 32-byte key")
    record = make_record(batch, {}, graph_mode, batch.num_admitted_draft_tokens is not None, key)
    n = len(batch.req_ids)
    record.update(
        rank=dist.get_rank(), step=_PREFILL_COUNTER,
        is_prefilling_host=[bool(x) for x in batch.is_prefilling_np[:n]],
        prefill_lengths_host=[int(x) for x in batch.prefill_len_np[:n]],
        computed_prefill_host=[int(x) for x in batch.num_computed_prefill_tokens_np[:n]],
    )
    with (Path(root) / f"prefill-rank-{record['rank']}-step-{_PREFILL_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _PREFILL_COUNTER += 1


_PACKET_LIMIT = 32
_PACKET_MAX_ROWS = 8
_PACKET_MAX_GROUPS = 16
_PACKET_COUNTS = {}
_PACKET_RECORDS = []
_PACKET_ARENA = None
_PACKET_DRAINED = False


def _prepare_packet_capture(device):
    import torch

    # Two row vectors plus one row vector per cache group, all int64.
    shape = (_PACKET_LIMIT, 2 + _PACKET_MAX_GROUPS, _PACKET_MAX_ROWS)
    if shape[0] * shape[1] * shape[2] * 8 > 64 * 1024:
        raise ValueError("verifier packet arena exceeds its fixed budget")
    return torch.empty(shape, dtype=torch.int64, device=device)


def _drain_packet_capture(root):
    global _PACKET_DRAINED
    if not _PACKET_RECORDS:
        return
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    snapshots = _PACKET_ARENA[:len(_PACKET_RECORDS)].cpu()
    for record, snapshot in zip(_PACKET_RECORDS, snapshots, strict=True):
        rows = record["real_rows"]
        ids = snapshot[0, :rows].tolist()
        starts = record["query_starts"]
        record["input_hmac"] = [
            hmac.new(key, json.dumps(ids[start:end]).encode(), hashlib.sha256).hexdigest()
            for start, end in zip(starts, starts[1:])
        ]
        record["positions"] = snapshot[1, :rows].tolist()
        record["cache_slots"] = snapshot[2:2 + record.pop("cache_groups"), :rows].tolist()
        with (root / f"packet-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")
    _PACKET_DRAINED = True


def observe_packet(batch, proposed, graph_mode, adaptive, slot_mappings):
    """Keep device row snapshots on-device until an out-of-wave drain."""
    global _PACKET_ARENA
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    enabled = (root / "packet-enabled").is_file()
    if not enabled:
        if _PACKET_ARENA is None and (root / "packet-prepare").is_file():
            _PACKET_ARENA = _prepare_packet_capture(slot_mappings.device)
        if _PACKET_ARENA is not None and not _PACKET_DRAINED and (root / "packet-drain").is_file():
            _drain_packet_capture(root)
        return
    if _PACKET_ARENA is None or _PACKET_DRAINED:
        raise ValueError("verifier packet capture requires fresh preallocated storage")
    step = len(_PACKET_RECORDS)
    if not proposed or step >= _PACKET_LIMIT:
        return
    owners = tuple(batch.req_ids)
    if (graph_mode != "NONE" or adaptive or batch.num_admitted_draft_tokens is not None
            or len(owners) not in (1, 2) or len(owners) != len(set(owners))
            or not 2 <= batch.num_tokens == batch.num_tokens_after_padding <= _PACKET_MAX_ROWS
            or any(batch.is_prefilling_np[:len(owners)])):
        return
    if _PACKET_COUNTS.get(owners, 0) >= 3:
        return

    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    starts = record["query_starts"]
    rows = record["real_rows"]
    if starts[0] != 0 or starts[-1] != rows or any(
        end - start != drafts + 1 or not 0 <= drafts <= 3
        for start, end, drafts in zip(starts, starts[1:], record["proposed_drafts"])
    ):
        return
    if (slot_mappings.ndim != 2 or not 1 <= slot_mappings.shape[0] <= _PACKET_MAX_GROUPS
            or slot_mappings.shape[1] < rows
            or batch.input_ids.ndim != 1 or len(batch.input_ids) < rows
            or batch.positions.ndim != 1 or len(batch.positions) < rows):
        raise ValueError("device packet capture did not cover the observed rows")
    groups = slot_mappings.shape[0]
    snapshot = _PACKET_ARENA[step]
    snapshot[0, :rows].copy_(batch.input_ids[:rows])
    snapshot[1, :rows].copy_(batch.positions[:rows])
    snapshot[2:2 + groups, :rows].copy_(slot_mappings[:, :rows])
    _PACKET_RECORDS.append(dict(record, rank=dist.get_rank(), step=step, cache_groups=groups))
    _PACKET_COUNTS[owners] = _PACKET_COUNTS.get(owners, 0) + 1

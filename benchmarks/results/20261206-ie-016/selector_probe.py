"""Snapshot only the native selector inputs for the admitted focal row."""
import os

import torch
from vllm.forward_context import get_forward_context


def capture():
    return getattr(get_forward_context(), "ie015_capture", None)


def record(context, stage, value):
    arena, request, row, geometry = context
    arena.record(request, "selector:" + stage, value.detach().contiguous(),
                 row=row, geometry=geometry, dtype=str(value.dtype))


def inputs(context, q, cache, table, owner, positions, lengths, visible, scores, **metadata):
    arena, _, row, _ = context
    if len(metadata) > 16 or scores.ndim != 1 or metadata["columns"] != scores.numel():
        raise ValueError("selector observation does not match its scored row")
    columns = scores.numel()
    page_size = cache.size(1)
    table_row = table.index_select(0, owner.long()).squeeze(0)
    logical = torch.arange(columns, dtype=torch.long, device=q.device)
    pages = table_row.index_select(0, logical // page_size)
    offsets = logical % page_size
    if columns * cache.size(-1) * cache.element_size() > 1024**2:
        raise ValueError("compressed key snapshot would exceed the private bound")
    keys = cache.view(torch.uint8)[pages.long().clamp(0, cache.size(0) - 1), offsets, 0]
    record(context, "logical-pages", pages)
    record(context, "key-bytes", keys)
    record(context, "query", q)
    record(context, "owner", owner)
    record(context, "position", positions[row:row + 1])
    record(context, "sequence-length", lengths.index_select(0, owner.long()))
    record(context, "visible", visible)
    record(context, "scores", scores)
    arena.ie016_metadata = dict(metadata, page_size=page_size, pages=cache.size(0),
                                key_dtype=str(cache.dtype))


def drain(arena, path):
    """Write root-private tensors after the original forward has drained."""
    metadata = getattr(arena, "ie016_metadata", None)
    if metadata is None:
        return
    raw = arena.arena[:arena.offset].cpu().numpy().tobytes()
    offset = 0
    values = {}
    for entry in arena.entries:
        end = offset + entry["bytes"]
        if entry["stage"].startswith("selector:"):
            dtype = getattr(torch, entry["dtype"].removeprefix("torch."))
            values[entry["stage"].removeprefix("selector:")] = torch.frombuffer(
                bytearray(raw[offset:end]), dtype=dtype).reshape(entry["shape"])
        offset = end
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        torch.save({"metadata": metadata, "tensors": values}, f)

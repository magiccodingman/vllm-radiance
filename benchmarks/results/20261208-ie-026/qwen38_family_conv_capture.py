"""Retain the same position-15 convolution contract at the primary and held-out GDN sites."""

import os
from pathlib import Path
import torch


def family_site(prefix):
    parts = prefix.split(".")
    if (
        len(parts) < 3
        or parts[-1] != "linear_attn"
        or parts[-3] != "layers"
        or parts[-2] not in ("1", "2")
    ):
        return None
    frame = ACTIVE.get()
    if frame is None or 15 not in frame["positions"]:
        return None
    role = "control" if frame["positions"] == [15] else "mtp"
    if role == "control" and not Path("/ie026-capture/pos15-recurrent-apply").is_file():
        return None
    if frame["positions"] != ([15] if role == "control" else [14, 15]):
        raise ValueError("unexpected family geometry")
    idx = frame["indices"][frame["positions"].index(15)]
    if idx != int(role == "mtp"):
        raise ValueError("invalid focal row")
    return frame, role, int(parts[-2]), idx


def family_history(prefix, storage, mixed, weight, bias, slot, accepted, start, stop):
    match = family_site(prefix)
    if match is None:
        return
    from spec_state_boundary import logical_convolution_window

    frame, role, layer, idx = match
    n = 5120
    width = 1 if role == "control" else 4
    if not (
        0 < slot < len(storage)
        and accepted == 1
        and start == 0
        and stop == width
        and tuple(mixed.shape) == (width, n)
        and tuple(weight.shape) == (n, 4)
        and tuple(storage.shape[1:]) == (n, 3 if width == 1 else 6)
        and bias is None
    ):
        raise ValueError("family operands outside archived native descriptor")
    if (
        mixed.dtype != torch.bfloat16
        or weight.dtype != mixed.dtype
        or storage.dtype != mixed.dtype
    ):
        raise ValueError("wrong family dtype")
    history = logical_convolution_window(
        storage[slot], mixed[:idx], 4, 0, dim_first=True
    )

    def copy(v):
        return v.detach().cpu().contiguous().clone()

    bucket = frame.setdefault("family_raw", {})
    if layer in bucket:
        raise ValueError("duplicate family history")
    bucket[layer] = dict(
        current=copy(mixed[idx]),
        history=copy(history),
        weight=copy(weight),
        bias=None,
        mixed_strides=tuple(mixed.stride()),
        storage_shape=tuple(storage.shape),
        storage_strides=tuple(storage.stride()),
        accepted=accepted,
        verifier_offset=idx,
    )


def family_split(prefix, values):
    match = family_site(prefix)
    if match is None:
        return
    frame, role, layer, idx = match
    entry = frame["family_raw"].pop(layer)
    rank = torch.distributed.get_rank()
    if (
        torch.distributed.get_world_size() != 2
        or rank not in (0, 1)
        or len(values) != 3
    ):
        raise ValueError("wrong rank or split")
    qkv = tuple(v[idx].detach().flatten().cpu().contiguous().clone() for v in values)
    if [v.numel() for v in qkv] != [1024, 1024, 3072] or any(
        v.dtype != torch.bfloat16 for v in qkv
    ):
        raise ValueError("family output geometry")
    path = Path(f"/ie026-capture/conv-l{layer}-rank{rank}-pos15.pt")
    if role == "control" and path.exists():
        path = path.with_suffix(".repeat.pt")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "wb"
    ) as out:
        torch.save(
            dict(layer=layer, rank=rank, role=role, position=15, entry=entry, qkv=qkv),
            out,
        )

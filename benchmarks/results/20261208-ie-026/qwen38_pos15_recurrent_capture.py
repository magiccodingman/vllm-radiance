"""Private effective-state capture for the established serial and four-row verifier calls."""

import os
from pathlib import Path
import torch
from qwen38_recurrent_capture import snapshot


def checked_slots(indices, accepted, cu, pool_size):
    if (
        tuple(indices.shape) != (1, 4)
        or tuple(cu.flatten().tolist()) != (0, 4)
        or tuple(accepted.flatten().tolist()) != (1,)
    ):
        raise ValueError("unrecognized Qwen3.8 packet or accepted state")
    slots = tuple(int(x) for x in indices[0].tolist())
    if len(set(slots)) != 4 or not all(0 < x < pool_size for x in slots):
        raise ValueError("aliased or invalid verifier state slots")
    return slots


def save_recurrent15(mode, values, slots, gated=False):
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    rank = get_tensor_model_parallel_rank()
    if rank not in (0, 1) or get_tensor_model_parallel_world_size() != 2:
        raise ValueError("wrong TP configuration")
    if sum(v.numel() * v.element_size() for v in values.values()) > 8 * 1024**2:
        raise ValueError("raw recurrence snapshot exceeds eight MiB")
    tensors = snapshot(values)
    # CPU clone severs any backing allocation shared by an indexed row.
    tensors = {k: v.clone() for k, v in tensors.items()}
    root = Path("/ie026-capture")
    path = root / f"rec15-{mode}-rank{rank}.pt"
    if mode == "control" and path.exists():
        path = path.with_suffix(".repeat.pt")
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
    ) as stream:
        torch.save(
            dict(
                rank=rank,
                mode=mode,
                position=15,
                slots=slots,
                gated=gated,
                values=tensors,
            ),
            stream,
        )

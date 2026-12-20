"""Retain one synthetic layer-zero recurrence row for isolated replay."""
from pathlib import Path
import os

import torch


def snapshot(values):
    tensors = {key: value.detach().contiguous().cpu() for key, value in values.items()}
    if sum(value.numel() * value.element_size() for value in tensors.values()) > 8 * 1024**2:
        raise ValueError("single-row recurrence capture exceeds eight MiB")
    if any(not value.isfinite().all() for value in tensors.values()):
        raise ValueError("single-row recurrence capture has nonfinite operands")
    return tensors


def before(frame, packed, a, b, A_log, dt_bias, conv_state, state, slots):
    if frame is None or frame["positions"] != [14]:
        return None
    if not frame["states"].get("single_row_r4d_applied") or slots.shape != (1,):
        raise ValueError("recurrence capture lacks verified serial convolution")
    slot = int(slots[0])
    if not 0 < slot < min(len(conv_state), len(state)):
        raise ValueError("recurrence capture slot is out of bounds")
    return snapshot(dict(packed=packed, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                         entry_state=state[slot], rolling_conv=conv_state[slot]))


def after(capture, output, state, slots):
    if capture is None:
        return
    capture.update(snapshot(dict(native_output=output, next_state=state[int(slots[0])])))
    rank = torch.distributed.get_rank()
    path = Path(f"/ie026-capture/recurrent-rank{rank}.pt")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(capture, stream)

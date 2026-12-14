"""Read-only GDN stage fingerprints for one marked serial decode step."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

import torch
from ie026_native_trace import digest

_ACTIVE = ContextVar("q38_serial_gdn_focal", default=None)


@contextmanager
def observe(step, positions):
    if step != 1 or positions != [11]:
        yield
        return
    frame = {}
    token = _ACTIVE.set(frame)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
    if set(frame) != {"input", "conv_entry", "recurrent_entry", "gates",
                      "conv_output", "core", "conv_exit", "recurrent_exit"}:
        raise ValueError("incomplete serial GDN focal capture")
    rank = torch.distributed.get_rank()
    path = Path(f"/ie026-capture/serial-gdn-stages-rank{rank}.json")
    with path.open("x", opener=_private_open) as stream:
        json.dump({"rank": rank, "step": step, "position": positions[0], "stages": frame}, stream)


def _private_open(path, flags):
    import os
    return os.open(path, flags, 0o600)


def active(prefix):
    if ".layers.0." in "." + prefix:
        return _ACTIVE.get()
    return None


def entry(frame, mixed, a, b, conv, recurrent, slots):
    if mixed.shape != (1, 5120) or a.shape != (1, 24) or b.shape != a.shape or slots.shape != (1,):
        raise ValueError("unexpected serial GDN focal geometry")
    slot = int(slots[0])
    if not 0 < slot < min(len(conv), len(recurrent)) or conv.shape[1:] != (5120, 3):
        raise ValueError("unowned serial GDN state slot")
    if frame:
        raise ValueError("duplicate serial GDN focal invocation")
    frame.update(input=digest(mixed), gates=[digest(a), digest(b)],
                 conv_entry=digest(conv[slot]), recurrent_entry=digest(recurrent[slot]))
    return slot


def result(frame, slot, packed, core, conv, recurrent):
    frame.update(conv_output=digest(packed), core=digest(core.reshape(1, 24, 128)),
                 conv_exit=digest(conv[slot]), recurrent_exit=digest(recurrent[slot]))

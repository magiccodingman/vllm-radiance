"""Separate passive position-16 observer. No writes to the historical correction ContextVar."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path

import torch
from ie026_native_trace import REQUEST, digest

SIDE16 = ContextVar("ie026_pos16_observer", default=None)


def focal16(prefix):
    frame = SIDE16.get()
    return (
        frame
        if frame is not None
        and prefix.split(".")[-3:] == ["layers", "0", "linear_attn"]
        else None
    )


def rows16(prefix, site, values):
    f = focal16(prefix)
    if f is None:
        return
    if site in f["rows"]:
        raise ValueError("duplicate side row")
    i = f["index"]
    f["rows"][site] = [None if v is None else digest(v[i]) for v in values]


def history16(prefix, storage, mixed, weight, bias, slot, accepted, start, stop):
    f = focal16(prefix)
    if f is None:
        return
    from spec_state_boundary import logical_convolution_window

    i = f["index"]
    if not (
        accepted == 1
        and start == 0
        and stop == f["width"]
        and 0 < slot < len(storage)
        and bias is None
        and tuple(weight.shape) == (5120, 4)
        and storage.shape[-1] == (3 if i == 0 else 6)
    ):
        raise ValueError("conv logical window")
    f["conv"] = dict(
        slot=slot,
        current=digest(mixed[i]),
        weight=digest(weight),
        history=digest(
            logical_convolution_window(storage[slot], mixed[:i], 4, 0, dim_first=True)
        ),
    )


def state16(prefix, storage, slots, phase):
    f = focal16(prefix)
    if f is None:
        return
    owned = [int(x) for x in slots.flatten().tolist()]
    if (
        len(owned) != f["width"]
        or len(set(owned)) != len(owned)
        or not all(0 < x < len(storage) for x in owned)
        or tuple(storage.shape[1:]) != (24, 128, 128)
    ):
        raise ValueError("unbound slot at position16")
    k = 0 if f["width"] == 1 else 1
    f["state"][phase] = dict(
        slots=owned,
        entry=digest(storage[owned[k]]),
        following=digest(storage[owned[min(k + 1, len(owned) - 1)]]),
    )


@contextmanager
def observe16(runner, scheduler, positions, selected, inputs_embeds, role):
    folder = Path("/ie026-capture")
    if (
        not (folder / "position15-enabled").is_file()
        or (role == "control" and not (folder / "layer2-joint").is_file())
        or not any(REQUEST.fullmatch(x) for x in scheduler.num_scheduled_tokens)
    ):
        yield
        return
    local = selected.tolist()
    axes = positions.reshape(-1, positions.shape[-1])[:, local].tolist()
    if 16 not in axes[0]:
        yield
        return
    width = 1 if role == "control" else 4
    expected = [16] if width == 1 else [14, 15, 16, 17]
    if (
        len(scheduler.num_scheduled_tokens) != 1
        or list(scheduler.num_scheduled_tokens.values()) != [width]
        or local != list(range(width))
        or any(a != expected for a in axes)
        or torch.distributed.get_world_size() != 2
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("unbound position16 packet")
    i = expected.index(16)
    from ie026_native_layers import LAYER, fingerprints

    rank = torch.distributed.get_rank()
    frame = dict(
        rank=rank,
        role=role,
        position=16,
        index=i,
        width=width,
        embedding=fingerprints(inputs_embeds, [i]),
        layers={},
        rows={},
        state={},
    )
    token = SIDE16.set(frame)
    try:
        with ExitStack() as stack:

            def hook(layer):
                def take(_module, _args, out):
                    if layer in frame["layers"]:
                        raise ValueError("duplicate decoder")
                    frame["layers"][layer] = fingerprints(out, [i])

                return take

            for name, module in runner.model.named_modules():
                match = LAYER.search(name)
                if match and "DecoderLayer" in type(module).__name__:
                    stack.callback(
                        module.register_forward_hook(hook(int(match[1]))).remove
                    )
            yield
        if (
            set(frame["layers"]) != set(range(64))
            or "conv" not in frame
            or set(frame["state"]) != ({"pre", "post"} if width == 1 else {"post"})
            or not {"qkvz", "ba", "convolution_split", "core"}.issubset(frame["rows"])
        ):
            raise ValueError("incomplete passive p16 record")
        path = folder / f"position16-rank{rank}.jsonl"
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a"
        ) as out:
            print(json.dumps(frame), file=out)
    finally:
        SIDE16.reset(token)

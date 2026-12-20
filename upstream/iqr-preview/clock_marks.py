"""On-device elapsed time between layer boundaries in an isolated TP1 graph."""

import ctypes as ct
import json
from contextlib import contextmanager
from unittest.mock import patch

import torch


def install(core):
    global marks, rate
    lib = ct.CDLL("/clock_marks.so")
    tick = lib.tick
    tick.argtypes = [ct.c_void_p, ct.c_void_p]
    rate = lib.khz()
    assert rate > 0
    marks = torch.zeros((40, 5), device="cuda", dtype=torch.int64)

    def hook(index):
        def stamp(*args):
            if torch.cuda.is_current_stream_capturing() and tick(
                marks.data_ptr() + index * 8,
                torch.cuda.current_stream().cuda_stream,
            ):
                raise RuntimeError("device clock marker failed")

        return stamp

    for i, layer in enumerate(core.layers):
        j = i * 5
        attn = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        layer.register_forward_pre_hook(hook(j))
        attn.register_forward_pre_hook(hook(j + 1))
        attn.register_forward_hook(hook(j + 2))
        layer.mlp.register_forward_pre_hook(hook(j + 3))
        layer.mlp.register_forward_hook(hook(j + 4))


@contextmanager
def observe(manager):
    orig = manager.run_fullgraph
    count = 0

    def step(desc):
        nonlocal count
        result = orig(desc)
        count += 1
        if count in (5, 10, 15, 20):
            ticks = marks.cpu().flatten()
            delta = ticks.diff()
            if ticks[0] <= 0 or delta.min() < 0:
                raise ValueError("nonmonotonic GPU timestamps")
            print(
                "IQMARK",
                json.dumps(
                    {
                        "step": count,
                        "khz": rate,
                        "us": (delta.double() * 1000 / rate).tolist(),
                    }
                ),
                flush=True,
            )
        return result

    with patch.object(manager, "run_fullgraph", step):
        yield

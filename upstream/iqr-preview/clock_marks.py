"""On-device elapsed time between layer boundaries in an isolated TP1 graph."""

import ctypes as ct
import json
import time
from contextlib import contextmanager
from unittest.mock import patch

import torch


def install(core):
    global marks, rate, tick
    lib = ct.CDLL("/clock_marks.so")
    tick = lib.tick
    tick.argtypes = [ct.c_void_p, ct.c_void_p]
    rate = lib.khz()
    assert rate > 0
    marks = torch.zeros(202, device="cuda", dtype=torch.int64)

    def hook(index):
        def stamp(*args):
            if torch.cuda.is_current_stream_capturing() and tick(
                marks.data_ptr() + index * 8,
                torch.cuda.current_stream().cuda_stream,
            ):
                raise RuntimeError("device clock marker failed")

        return stamp

    for i, layer in enumerate(core.layers):
        j = i * 5 + 1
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
        count += 1
        if count not in (5, 10, 15, 20):
            return orig(desc)
        stream = torch.cuda.current_stream()
        stream.synchronize()
        a = time.perf_counter()
        if tick(marks.data_ptr(), stream.cuda_stream):
            raise RuntimeError("start clock failed")
        result = orig(desc)
        b = time.perf_counter()
        if tick(marks.data_ptr() + 201 * 8, stream.cuda_stream):
            raise RuntimeError("end clock failed")
        stream.synchronize()
        c = time.perf_counter()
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
                    "host_submit_us": (b - a) * 1e6,
                    "host_wall_us": (c - a) * 1e6,
                    "head_us": delta[0].item() * 1000 / rate,
                    "tail_us": delta[-1].item() * 1000 / rate,
                    "us": (delta[1:-1].double() * 1000 / rate).tolist(),
                }
            ),
            flush=True,
        )
        return result

    with patch.object(manager, "run_fullgraph", step):
        yield

"""Opt-in observer for one selected target graph per worker and wave."""

import ctypes
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import torch

_trace_flag = Path("/a12-control/trace-next")
STEADY_ROUND = 8
_seen = {}


@cache
def _api():
    api = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    for name in ("roctxProfilerResume", "roctxProfilerPause"):
        function = getattr(api, name)
        function.argtypes = (ctypes.c_uint64,)
        function.restype = ctypes.c_int
    api.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    api.roctxRangePushA.restype = ctypes.c_int
    api.roctxRangePop.argtypes = ()
    api.roctxRangePop.restype = ctypes.c_int
    return api


@contextmanager
def trace_target_graph(batch):
    if batch.num_tokens != 4 or batch.num_reqs != 1 or not _trace_flag.is_file():
        yield
        return
    mode = _trace_flag.read_text().strip()
    if mode not in ("sync", "trace"):
        raise ValueError("unknown graph observation mode")
    ordinal = _seen.get(mode, 0) + 1
    _seen[mode] = ordinal
    if ordinal != STEADY_ROUND:
        yield
        return

    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device)
    stream.synchronize()
    if mode == "sync":
        yield
        stream.synchronize()
    else:
        api = _api()
        if api.roctxProfilerResume(0):
            raise RuntimeError("could not start ROCm selected-region tracing")
        try:
            api.roctxRangePushA(f"a12-target-device-{device}-m4-c1".encode())
            try:
                yield
                stream.synchronize()
            finally:
                api.roctxRangePop()
        finally:
            if api.roctxProfilerPause(0):
                raise RuntimeError("could not stop ROCm selected-region tracing")
    Path(f"/a12-control/{mode}-complete-device-{device}").write_text(f"{os.getpid()} {ordinal}\n")

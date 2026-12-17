"""Opt-in observer for one isolated target graph per worker and traced wave."""

import ctypes
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import torch

_trace_flag = Path("/a12-control/trace-next")
_captured = False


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
    global _captured
    if _captured or batch.num_tokens != 4 or batch.num_reqs != 1 or not _trace_flag.is_file():
        yield
        return
    _captured = True
    device = torch.cuda.current_device()
    torch.cuda.current_stream(device).synchronize()
    api = _api()
    if api.roctxProfilerResume(0):
        raise RuntimeError("could not start ROCm selected-region tracing")
    try:
        api.roctxRangePushA(f"a12-target-device-{device}-m4-c1".encode())
        try:
            yield
            torch.cuda.current_stream(device).synchronize()
        finally:
            api.roctxRangePop()
    finally:
        if api.roctxProfilerPause(0):
            raise RuntimeError("could not stop ROCm selected-region tracing")
    Path(f"/a12-control/trace-complete-device-{device}").write_text(f"{os.getpid()}\n")

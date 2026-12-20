"""Bounded ROCm dispatch witness for one explicit Flash-Next request."""
from contextlib import contextmanager
from ctypes import CDLL, c_char_p, c_uint64
from functools import lru_cache, wraps
import os
import re


REQUEST = "ie026-flash-next-csharp-trace"
WORKER_REQUEST = re.compile(r"cmpl-ie026-flash-next-csharp-trace-0(?:-[0-9a-f]{8})?")
MAX_STEPS = 24


@lru_cache(maxsize=1)
def load_roctx():
    library = CDLL("librocprofiler-sdk-roctx.so.1")
    library.roctxProfilerResume.argtypes = [c_uint64]
    library.roctxProfilerPause.argtypes = [c_uint64]
    library.roctxRangePushA.argtypes = [c_char_p]
    library.roctxRangePop.argtypes = []
    return library


@contextmanager
def selected_range(label):
    roctx = load_roctx()
    if roctx.roctxProfilerResume(0):
        raise RuntimeError("could not resume the selected ROCm trace")
    roctx.roctxRangePushA(label.encode("ascii"))
    try:
        print(f"Flash-Next trace admission: {label}", flush=True)
        yield
    finally:
        roctx.roctxRangePop()
        roctx.roctxProfilerPause(0)


def trace_focal(function):
    @wraps(function)
    def execute(self, scheduler_output, *args, **kwargs):
        if os.environ.get("RADIANCE_FLASHNEXT_TRACE") != "1":
            return function(self, scheduler_output, *args, **kwargs)
        ids = scheduler_output.num_scheduled_tokens
        selected = [key for key in ids if WORKER_REQUEST.fullmatch(key)]
        steps = getattr(self, "_radiance_flashnext_trace_steps", 0)
        if not selected or steps >= MAX_STEPS:
            return function(self, scheduler_output, *args, **kwargs)
        if len(ids) != 1 or len(selected) != 1:
            raise ValueError("Flash-Next trace requires the one isolated request")
        self._radiance_flashnext_trace_steps = steps + 1
        label = f"flashnext-focal-step-{steps + 1}-tokens-{ids[selected[0]]}"
        with selected_range(label):
            return function(self, scheduler_output, *args, **kwargs)
    return execute

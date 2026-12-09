"""ROCTx selected-region marks for the native stock projection only."""
from ctypes import CDLL, c_char_p, c_uint64
from functools import lru_cache
from pathlib import Path
import json

ROOT = Path("/width-layer-captures")
LIB = "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_core/lib/librocprofiler-sdk-roctx.so.1"


@lru_cache
def roctx():
    lib = CDLL(LIB)
    lib.roctxRangePushA.argtypes = [c_char_p]
    lib.roctxRangePop.argtypes = []
    lib.roctxProfilerResume.argtypes = [c_uint64]
    lib.roctxProfilerPause.argtypes = [c_uint64]
    return lib


def trace_linear(linear, x):
    from vllm.forward_context import get_forward_context

    event = getattr(get_forward_context(), "radiance_hc_event", None)
    if event is None or event[0] not in ("solo-trace", "mixed-trace"):
        return linear(x)

    import os
    import torch
    from replay_gemm import digest

    label, owner, row, position, token = event
    rank = torch.distributed.get_rank()
    m = 1 if label == "solo-trace" else 1418
    if row != 0 or position != 12298 or tuple(x.shape) != (m, 8192):
        raise ValueError("invalid projection trace geometry")
    marker = f"radiance_hc_m{m}_rank{rank}_p{position}"
    meta = dict(marker=marker, rank=rank, pid=os.getpid(), owner=owner, token=token,
                position=position, shape=list(x.shape), stride=list(x.stride()),
                activation=digest(x[row]), weight=digest(linear.weight))
    lib = roctx()
    torch.cuda.synchronize(x.device)
    if lib.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCTx profiler resume failed")
    try:
        lib.roctxRangePushA(marker.encode())
        try:
            result = linear(x)
            torch.cuda.synchronize(x.device)
        finally:
            lib.roctxRangePop()
    finally:
        if lib.roctxProfilerPause(0) != 0:
            raise RuntimeError("ROCTx profiler pause failed")
    with (ROOT / f"roctx-{label}-rank{rank}.json").open("x") as stream:
        json.dump(meta, stream, indent=2)
        stream.write("\n")
    return result

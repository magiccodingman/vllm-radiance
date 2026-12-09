"""Experimental gfx1201 stock-order BF16 low-rank projection."""
import ctypes
from functools import lru_cache
from pathlib import Path


@lru_cache
def _library(path):
    lib = ctypes.CDLL(str(path))
    for name in ("radiance_stock_order", "radiance_gdn_stock_order", "radiance_shared_gate_order"):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
    return lib


def project(x, weight, library=None):
    return _project(x, weight, library, 8192, 256, "radiance_stock_order")


def project_gdn(x, weight, library=None):
    return _project(x, weight, library, 2048, 2048, "radiance_gdn_stock_order")


def project_shared_gate(x, weight, library=None):
    return _project(x, weight, library, 2048, 512, "radiance_shared_gate_order")


def _project(x, weight, library, width, outputs, entry):
    import torch

    if (x.ndim != 2 or x.shape[1] != width or not 1 <= x.shape[0] <= 4352
            or tuple(weight.shape) != (outputs, width)
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not x.is_cuda or x.device != weight.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or x.data_ptr() % 16 or weight.data_ptr() % 16):
        raise ValueError("unsupported stock-order projection descriptor")
    props = torch.cuda.get_device_properties(x.device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx1201":
        raise ValueError("stock-order projection requires gfx1201")
    lib = _library(library or Path(__file__).with_name("stock-order.so"))
    out = torch.empty((x.shape[0], outputs), dtype=x.dtype, device=x.device)
    stream = torch.cuda.current_stream(x.device)
    status = getattr(lib, entry)(x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                                     len(x), stream.cuda_stream)
    if status:
        raise RuntimeError(f"stock-order HIP launch failed: {status}")
    return out

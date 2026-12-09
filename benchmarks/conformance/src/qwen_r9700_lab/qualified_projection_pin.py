"""Opt-in verifier experiment for one witnessed descriptor and ROCm stack."""

import ctypes
import functools
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError


@functools.lru_cache(maxsize=1)
def _load():
    package = Path("/ie009-native")
    library = ctypes.CDLL(str(package / "ie009-native.so"))
    method = library.ie009_pin_qkv_async
    method.argtypes = [ctypes.c_char_p] + [ctypes.c_void_p] * 4
    method.restype = ctypes.c_int
    receipt = json.loads((package / "qkv-rocprof.json").read_text())
    symbol = receipt["evidence"][0]["kernel"].removesuffix(".kd").encode()
    return library, method, symbol


def project_frozen_prefill(linear, rows):
    import torch

    if (tuple(rows.shape) != (2834, 2048) or tuple(linear.weight.shape) != (4608, 2048)
            or rows.dtype != torch.bfloat16 or linear.weight.dtype != rows.dtype
            or not rows.is_contiguous() or not linear.weight.is_contiguous()
            or linear.bias is not None or type(linear.quant_method).__name__ != "UnquantizedLinearMethod"):
        raise DiagnosticError("pinned prefill descriptor differs from the qualified witness")
    _, method, symbol = _load()
    output = torch.empty((len(rows), linear.weight.shape[0]), dtype=rows.dtype, device=rows.device)
    status = method(symbol, rows.data_ptr(), linear.weight.data_ptr(), output.data_ptr(),
                    torch.cuda.current_stream(rows.device).cuda_stream)
    if status:
        raise DiagnosticError(f"pinned prefill kernel rejected the descriptor: {status}")
    return output

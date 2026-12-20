"""Experimental BF16 width-128 GDN sigmoid normalization kernel."""
import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice


@triton.jit
def _gated_norm128(x_ptr, z_ptr, w_ptr, y_ptr, x_rows: tl.constexpr, z_rows: tl.constexpr,
                   heads: tl.constexpr, epsilon: tl.constexpr, math: tl.constexpr):
    row = tl.program_id(0)
    token, head = row // heads, row % heads
    offset = tl.arange(0, 128)
    x = tl.load(x_ptr + token * x_rows + head * 128 + offset)
    z = tl.load(z_ptr + token * z_rows + head * 128 + offset)
    w = tl.load(w_ptr + offset)
    if math == "fp64":
        x, z, w = x.to(tl.float64), z.to(tl.float64), w.to(tl.float64)
    else:
        x, z, w = x.to(tl.float32), z.to(tl.float32), w.to(tl.float32)
    variance = tl.sum(x * x, axis=0) * (1.0 / 128.0)
    if math == "fp64":
        rms = 1.0 / libdevice.sqrt(variance + epsilon)
        sigmoid = 1.0 / (1.0 + libdevice.exp(-z))
    else:
        rms = tl.rsqrt(variance + epsilon)
        if math == "precise_sigmoid":
            sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-z))
        else:
            sigmoid = 1.0 / (1.0 + tl.exp(-z))
    tl.store(y_ptr + row * 128 + offset, ((x * rms) * w) * sigmoid)


def fused_norm(x, z, weight, epsilon, math="fast", output_dtype=torch.bfloat16):
    if (x.dtype != torch.bfloat16 or z.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.shape != z.shape or x.ndim != 3 or x.shape[-1] != 128
            or x.stride()[-2:] != (128, 1) or z.stride()[-2:] != (128, 1)
            or weight.shape != (128,) or not weight.is_contiguous()
            or not x.is_cuda or x.device != z.device or x.device != weight.device
            or x.stride(0) < x.shape[1] * 128 or z.stride(0) < z.shape[1] * 128):
        raise ValueError("Unsupported fused GDN normalization geometry")
    out = torch.empty(x.shape, device=x.device, dtype=output_dtype)
    _gated_norm128[(x.shape[0] * x.shape[1],)](
        x, z, weight, out, x.stride(0), z.stride(0), x.shape[1], epsilon, math,
        num_warps=4, enable_fp_fusion=False,
    )
    return out



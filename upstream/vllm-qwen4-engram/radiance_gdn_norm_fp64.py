"""Opt-in width-128 sigmoid GDN reference for the qualified gfx1201 descriptor."""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice


@triton.jit
def _sigmoid_norm128_fp64(x_ptr, z_ptr, w_ptr, y_ptr):
    row = tl.program_id(0)
    token, head = row // 16, row % 16
    offset = tl.arange(0, 128)
    x = tl.load(x_ptr + token * 2048 + head * 128 + offset).to(tl.float64)
    z = tl.load(z_ptr + token * 6144 + head * 128 + offset).to(tl.float64)
    w = tl.load(w_ptr + offset).to(tl.float64)
    variance = tl.sum(x * x, axis=0) * (1.0 / 128.0)
    rms = 1.0 / libdevice.sqrt(variance + 1e-6)
    sigmoid = 1.0 / (1.0 + libdevice.exp(-z))
    tl.store(y_ptr + row * 128 + offset, ((x * rms) * w) * sigmoid)


def gated_norm_fp64(x, z, weight, *, epsilon, activation, norm_before_gate, group_size):
    """Run the opt-in experiment. Callers retain stock dispatch for other inputs."""
    if (
        not x.is_cuda
        or not torch.version.hip
        or x.device != z.device
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or z.dtype != x.dtype
        or weight.dtype != x.dtype
        or x.ndim != 3
        or tuple(x.shape[1:]) != (16, 128)
        or x.shape[0] not in (4, 8, 16, 32, 64)
        or x.shape != z.shape
        or x.stride() != (2048, 128, 1)
        or z.stride() != (6144, 128, 1)
        or weight.shape != (128,)
        or not weight.is_contiguous()
        or epsilon != 1e-6
        or activation != "sigmoid"
        or not norm_before_gate
        or group_size is not None
    ):
        raise ValueError("unsupported FP64 GDN normalization descriptor")
    architecture = torch.cuda.get_device_properties(x.device).gcnArchName.partition(":")[0]
    if architecture != "gfx1201":
        raise ValueError("FP64 GDN normalization experiment requires gfx1201")
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    _sigmoid_norm128_fp64[(x.shape[0] * 16,)](
        x, z, weight, output, num_warps=4, enable_fp_fusion=False
    )
    return output

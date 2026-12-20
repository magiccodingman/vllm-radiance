"""Experimental fused inverse permutation and top-eight weighted sum for TP1."""

import torch
import triton
import triton.language as tl


@triton.jit
def _combine8(D, I, P, O, VT: tl.constexpr, TILE: tl.constexpr):
    m = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    total = tl.full((TILE,), 0.0, tl.float32)
    # Match ATen's independent accumulation lanes before combining.
    for lane in tl.static_range(VT):
        partial = tl.full((TILE,), 0.0, tl.float32)
        for j in tl.static_range(8 // VT):
            i = m * 8 + j * VT + lane
            source = tl.load(I + i)
            weight = tl.load(P + i).to(tl.float32)
            value = tl.load(D + source * 2048 + cols).to(tl.float32)
            partial += value * weight
        total += partial
    tl.store(O + m * 2048 + cols, total)


def combine8(down, inv, probs, vt=4):
    """Internal inputs from Transport.order. Preserve FP32 product rounding."""
    m, top = probs.shape
    if not (
        vt in (1, 2, 4)
        and 1 <= m <= 64
        and top == 8
        and down.shape == (8 * m, 2048)
        and down.dtype == torch.bfloat16
        and inv.shape == (8 * m,)
        and inv.dtype == torch.int32
        and probs.dtype in (torch.bfloat16, torch.float32)
        and down.device == probs.device == inv.device
        and down.is_cuda
        and down.is_contiguous()
        and inv.is_contiguous()
    ):
        raise ValueError("unsupported IQ5R gather")
    out = down.new_empty((m, 2048))
    _combine8[(m, 16)](
        down, inv, probs.contiguous(), out, vt, 128, num_warps=2, enable_fp_fusion=False
    )
    return out

"""Research-only stock-order gfx1201 projection for one pinned descriptor."""
import torch
import triton
import triton.language as tl


@triton.jit
def kernel(x, weight, output, m, stagger: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    columns = tl.program_id(1) * 16 + tl.arange(0, 16)
    start = ((tl.program_id(1) // 4) % 16) * 8 if stagger else 0
    inner = tl.arange(0, 16)
    acc = tl.full((16, 16), 0, tl.float32)
    for tile in range(128):
        k = ((tile + start) % 128) * 16 + inner
        a = tl.load(x + rows[:, None] * 2048 + k[None, :], rows[:, None] < m, other=0)
        w = tl.load(weight + columns[None, :] * 2048 + k[:, None])
        acc = tl.dot(a, w, acc)
    tl.store(output + rows[:, None] * 2048 + columns[None, :], acc, rows[:, None] < m)


def project(x, weight, *, stagger=True):
    if (x.ndim != 2 or x.shape[1] != 2048 or not 1 <= len(x) <= 4352
            or weight.shape != (2048, 2048) or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype or not x.is_cuda or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("unsupported WMMA projection descriptor")
    if torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("WMMA projection requires gfx1201")
    output = torch.empty_like(x)
    kernel[(triton.cdiv(len(x), 16), 128)](x, weight, output, len(x), stagger, num_warps=4)
    return output

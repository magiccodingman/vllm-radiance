"""Fixed shape-independent K walk for the bounded BF16 HC replay."""
from hashlib import sha256
import re

import torch
import triton
import triton.language as tl


@triton.jit
def _fixed_hc_down(x, w, y, rows, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(8192 // BK):
        kk = start * BK + k
        a = tl.load(x + m[:, None] * 8192 + kk[None, :], m[:, None] < rows, 0)
        b = tl.load(w + n[None, :] * 8192 + kk[:, None])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    tl.store(y + m[:, None] * 256 + n[None, :], acc.to(tl.bfloat16),
             m[:, None] < rows)


def project(x, weight):
    m = x.shape[0]
    result = torch.empty((m, 256), dtype=torch.bfloat16, device=x.device)
    compiled = _fixed_hc_down[(triton.cdiv(m, 16), 8)](
        x, weight, result, m, 16, 32, 64, num_warps=4, num_stages=1,
    )
    return result, compiled


def dispatch(compiled):
    isa = compiled.asm.get("amdgcn")
    if not isinstance(isa, str):
        return {"amdgcn_sha256": None, "matrix_instructions": []}
    return {
        "amdgcn_sha256": sha256(isa.encode()).hexdigest(),
        "matrix_instructions": sorted(set(re.findall(r"\bv_(?:wmma|mfma)_[A-Za-z0-9_]+", isa))),
    }

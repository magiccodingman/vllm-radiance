"""Bounded exact vocabulary projection for the authenticated successor experiment."""

from time import perf_counter

import torch

from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

TILE_COLUMNS = 6144
MAX_TILE_WORKSPACE_BYTES = 64 * 1024**2


def project_focal(hidden, weight):
    if (hidden.shape != (4, 2048) or weight.shape != (124160, 2048)
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or weight.device != hidden.device or not weight.is_contiguous()):
        raise ValueError("unsupported staged successor vocabulary descriptor")
    hidden = hidden.contiguous()
    started = perf_counter()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    output = hidden.new_empty((len(hidden), len(weight)))
    peak_workspace = 0
    for start in range(0, len(weight), TILE_COLUMNS):
        stop = min(start + TILE_COLUMNS, len(weight))
        columns = stop - start
        descriptor = Descriptor(CertifiedArithmetic.STAGED, columns, hidden.shape[1],
                                fallback_capacity=len(hidden) * columns // 8)
        workspace = descriptor.workspace_bytes(len(hidden))
        if workspace > MAX_TILE_WORKSPACE_BYTES:
            raise ValueError("successor vocabulary tile exceeds the declared workspace cap")
        peak_workspace = max(peak_workspace, workspace)
        plan = PreparedProjection(descriptor, weight[start:stop], len(hidden))
        output[:, start:stop].copy_(plan.run(hidden))
        del plan
    last.record()
    if not torch.isfinite(output).all().item():
        raise ValueError("successor vocabulary arithmetic rejected at least one focal word")
    return output, {
        "max_tile_columns": TILE_COLUMNS,
        "max_declared_tile_workspace_bytes": peak_workspace,
        "project_and_copy_gpu_ms": first.elapsed_time(last),
        "project_and_copy_wall_ms": (perf_counter() - started) * 1000,
    }

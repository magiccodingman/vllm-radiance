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


class PreparedVocabularyWindow:
    """A single immutable width-four plan for bounded eager verification."""

    MAX_BYTES = 768 * 1024**2
    ROWS = 4

    def __init__(self, weight):
        if weight.shape != (124160, 2048) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("unsupported prepared vocabulary shard")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("the prepared vocabulary window requires eager initialization")
        self.weight = weight
        self.stream = torch.cuda.current_stream(weight.device)
        self.ranges = [(start, min(start + TILE_COLUMNS, len(weight)))
                       for start in range(0, len(weight), TILE_COLUMNS)]
        descriptors = [
            Descriptor(CertifiedArithmetic.STAGED, stop - start, weight.shape[1],
                       fallback_capacity=self.ROWS * (stop - start) // 8)
            for start, stop in self.ranges
        ]
        self.declared_bytes = (
            sum(desc.workspace_bytes(self.ROWS) + 2 * self.ROWS * desc.n for desc in descriptors)
            + 2 * self.ROWS * (weight.shape[0] + weight.shape[1])
        )
        if (self.declared_bytes > self.MAX_BYTES
                or torch.cuda.mem_get_info(weight.device)[0] < self.declared_bytes + 256 * 1024**2):
            raise ValueError("prepared vocabulary window exceeds its device memory envelope")
        before = torch.cuda.memory_allocated(weight.device)
        self.input = weight.new_empty((self.ROWS, weight.shape[1]))
        self.output = weight.new_empty((self.ROWS, weight.shape[0]))
        self.plans = [
            PreparedProjection(desc, weight[start:stop], self.ROWS)
            for desc, (start, stop) in zip(descriptors, self.ranges, strict=True)
        ]
        self.resident_bytes = torch.cuda.memory_allocated(weight.device) - before
        if self.resident_bytes > self.MAX_BYTES:
            raise ValueError("prepared vocabulary allocation exceeded its measured cap")

    def run(self, hidden, weight):
        if (weight is not self.weight or hidden.dtype != self.input.dtype
                or hidden.device != self.input.device or hidden.ndim != 2
                or hidden.shape[1] != self.input.shape[1] or not 1 <= len(hidden) <= self.ROWS
                or torch.cuda.current_stream(weight.device) != self.stream
                or torch.cuda.is_current_stream_capturing()):
            raise ValueError("prepared vocabulary window changed admission geometry")
        self.input[:len(hidden)].copy_(hidden)
        if len(hidden) < self.ROWS:
            self.input[len(hidden):].zero_()
        for (start, stop), plan in zip(self.ranges, self.plans, strict=True):
            self.output[:, start:stop].copy_(plan.run(self.input))
        result = self.output[:len(hidden)]
        if not torch.isfinite(result).all().item():
            raise ValueError("prepared vocabulary arithmetic rejected an active row")
        return result

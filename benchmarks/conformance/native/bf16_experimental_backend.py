"""Prepared private-stream BF16 projection plans for offline research."""

import torch
import triton

from bf16_certified_digit_pipeline import Pipeline
from bf16_dual_wmma_prefill import launch as launch_wmma
from bf16_fused_exact_prefill import run_fused
from bf16_integer_decode import merge
from bf16_integer_tiles import allocations, launch as launch_integer
from invariant_bf16_screen import project
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, CertifiedArithmetic, Descriptor, Schedule


def validate_tensor(tensor, shape, device):
    if (tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16
            or tensor.device != device or not tensor.is_contiguous()):
        raise ValueError("expected contiguous BF16 on the prepared device and shape")


def launch_k128(x, w, out):
    m, k = x.shape
    n = len(w)
    project[(triton.cdiv(m, 64), n // 64)](
        x, w, out, m, n, k, 64, 128, 2, 64, num_warps=4,
        num_stages=1, enable_fp_fusion=False,
    )


class PreparedProjection:
    """Warm before capture. Each plan owns writable output and scratch.

    Keep weights immutable and use the plan serially on one stream. An exact
    rejection is represented by the descriptor's reserved BF16 word.
    Approximate contracts require finite operands and declare no result
    for nonfinite inputs. The plan never falls back to another contract.
    Per-call weight plans pack explicit weights inside each invocation.
    Capture callers retain all weight tensors and consume output before reuse.
    """

    def __init__(self, descriptor: Descriptor, weights, rows, *, schedule=Schedule.ESTABLISHED,
                 repack_each_run=False):
        descriptor.validate_schedule(schedule)
        if repack_each_run and not descriptor.certified:
            raise ValueError("per-call weights require certified execution")
        self._repack_each_run = repack_each_run
        size = descriptor.workspace_bytes(rows)
        device = weights.device
        if device.type != "cuda" or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("expected a gfx1201 device")
        validate_tensor(weights, (descriptor.n, descriptor.k), device)
        if schedule is Schedule.HC_K128_ALIGNED and weights.data_ptr() % 256:
            raise ValueError("HC K128 requires 256-byte-aligned weights")
        self._schedule = schedule
        self._descriptor = descriptor
        self._weights = weights
        self._rows = rows
        if descriptor.certified:
            self._pipeline = Pipeline(None, weights, rows=rows, fallback_capacity=descriptor.certified_capacity(rows),
                                      low_stats=descriptor.arithmetic is CertifiedArithmetic.SPARSE,
                                      compact=descriptor.arithmetic is CertifiedArithmetic.COMPACT)
            self._output = self._pipeline.output
            if self._pipeline.explicit_bytes() - self._output.numel() * self._output.element_size() != size:
                raise RuntimeError("prepared certified BF16 workspace differs from descriptor")
        else:
            self._output = torch.empty((rows, descriptor.n), dtype=weights.dtype, device=device)
        self._workspace_bytes = size
        if descriptor.arithmetic is Arithmetic.EXACT_TILED:
            with torch.cuda.device(device):
                self._partials, self._exponents = allocations(rows, descriptor.n, descriptor.k, 128, wide=True)

    @property
    def output(self):
        return self._output

    @property
    def workspace_bytes(self):
        return self._workspace_bytes

    @property
    def descriptor(self):
        return self._descriptor

    def repack_weights(self, weights):
        """Reuse certified scratch on the same stream after consuming the old output."""
        descriptor = self._descriptor
        if not descriptor.certified or self._repack_each_run or torch.cuda.is_current_stream_capturing():
            raise ValueError("weight repacking requires eager certified execution")
        validate_tensor(weights, (descriptor.n, descriptor.k), self._weights.device)
        if weights.untyped_storage().data_ptr() == self._output.untyped_storage().data_ptr():
            raise ValueError("weights must not alias plan output")
        self._pipeline.pack_weights(weights)
        self._weights = weights

    def run(self, inputs, *, weights=None):
        """Per-call weight plans retain no packed-weight assumption across launches."""
        if self._repack_each_run != (weights is not None):
            raise ValueError("weight argument must match the prepared weight lifetime")

        descriptor = self._descriptor
        validate_tensor(inputs, (self._rows, descriptor.k), self._weights.device)
        if inputs.untyped_storage().data_ptr() == self._output.untyped_storage().data_ptr():
            raise ValueError("inputs must not alias plan output")
        arithmetic = descriptor.arithmetic
        if descriptor.certified:
            plan = self._pipeline
            sparse = arithmetic is CertifiedArithmetic.SPARSE
            if weights is not None:
                validate_tensor(weights, (descriptor.n, descriptor.k), self._weights.device)
                if weights.untyped_storage().data_ptr() == self._output.untyped_storage().data_ptr():
                    raise ValueError("weights must not alias plan output")
                plan.pack_weights(weights)
            plan.packing(inputs)
            plan.product(block_k=128, omit_low_product=sparse)
            plan.certification(low_a=plan.low_a, low_b=plan.low_b)
            if sparse:
                plan.correct_sparse_center(extended=descriptor.extend_fallback, inputs=inputs)
            else:
                plan.fallback(narrow_first=True, extended=descriptor.extend_fallback, inputs=inputs)
        elif arithmetic is Arithmetic.EXACT_TILED:
            launch_integer(inputs, self._weights, self._partials, self._exponents, 128, wide=True)
            merge(self._partials, self._exponents, self._output, wide=True)
        elif arithmetic is Arithmetic.EXACT_FUSED:
            run_fused(inputs, self._weights, self._output)
        elif arithmetic is Arithmetic.DUAL:
            launch_wmma("dual", inputs, self._weights, self._output, 128)
        elif arithmetic is Arithmetic.GROUP2:
            if self._schedule is Schedule.HC_K128_ALIGNED:
                if inputs.data_ptr() % 256:
                    raise ValueError("HC K128 requires 256-byte-aligned inputs")
                launch_k128(inputs, self._weights, self._output)
            else:
                launch_wmma("group2", inputs, self._weights, self._output, 64)
        return self._output

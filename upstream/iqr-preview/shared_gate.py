"""Qwen4 TP1 shared expert only. Both weights must use rotated I8."""

import ctypes as ct

import torch


class SharedGate:
    def __init__(self, gate, down):
        if not (
            gate.rotated
            and down.rotated
            and gate.device == down.device
            and gate.shape == (1024, 2048)
            and down.shape == (2048, 512)
        ):
            raise ValueError("expected Qwen4 35B rotated shared projections")
        self.device = gate.device
        # The pinned library keys its split counter by (stream, output pointer).
        # Keep the intermediate stable from eager warm-up through graph replay.
        self.stream = torch.cuda.current_stream(self.device)
        self.intermediate = torch.empty((64, 512), dtype=torch.int8, device=self.device)
        self.gate = gate
        self.down = down
        plugin = gate.plugin
        self.ops = (
            gate.quant,
            plugin.r4d_rad_gemm_i8a8_gated,
            plugin.r4d_rad_gemm_i8a8_m16,
            plugin.r4d_rad_gemm_i8a8_gated_scratch,
            plugin.r4d_rad_gemm_i8a8_m16_scratch,
        )
        self.apply = ct.CDLL("/shared_gate.so").shared_gate
        self.apply.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_void_p, ct.c_int64]
        self.apply.restype = ct.c_int64

    def __call__(self, x):
        if not (
            x.ndim == 2
            and x.shape[1] == 2048
            and 1 <= x.shape[0] <= 64
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.device == self.device
            and torch.cuda.current_stream() == self.stream
            and torch.cuda.current_device() == self.device.index
        ):
            raise ValueError("expected 1–64 contiguous local BF16 rows")
        m = x.shape[0]

        def planes(k):
            return (
                x.new_empty((m, k), dtype=torch.int8),
                x.new_empty((m, k // 128), dtype=torch.float32),
            )

        y = torch.empty_like(x)
        arrays = (
            x,
            *planes(2048),
            *self.gate.planes,
            self.intermediate[:m],
            x.new_empty((m, 4), dtype=torch.float32),
            *self.down.planes,
            y,
        )
        ptrs = (ct.c_void_p * 10)(*(a.data_ptr() for a in arrays))
        args = (*self.ops, torch.cuda.current_stream().cuda_stream, ptrs, m)
        need = self.apply(*args, None, -1)
        if not 0 < need <= 16 * 1024**2:
            raise RuntimeError(("shared scratch", need))
        scratch = x.new_empty(need, dtype=torch.uint8)
        rc = self.apply(*args, scratch.data_ptr(), need)
        if rc:
            raise RuntimeError(("shared gate", rc))
        return y

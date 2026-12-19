"""Packed Qwen4 TP1 trunk and head. Use only with the pinned RAD index."""

import ctypes as ct

import torch


class Dense:
    def __init__(self, plugin, adapter, f, weight):
        if weight.encoding not in (5, 6) or len(weight.shape) != 2:
            raise ValueError("expected INT8 checkpoint matrix")
        n, k = self.shape = weight.shape
        self.plugin = plugin
        self.adapter = adapter
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.rotated = weight.encoding == 6
        f.seek(8450240 + 568 * weight.encoding)
        descriptor = f.read(568)
        if len(descriptor) != 568:
            raise ValueError("truncated descriptor")
        self.quant = (
            plugin.r4d_rad_had_quant_act_i8g
            if self.rotated
            else plugin.r4d_rad_quant_act_i8g
        )
        p, i = ct.c_void_p, ct.c_int
        pack = adapter.dense_pack
        pack.argtypes = [p, p, i, i, i, i, p, p]
        self.planes = []
        for j, dtype in enumerate((torch.int8, torch.bfloat16)):
            data = torch.frombuffer(bytearray(weight.read(f, j)), dtype=dtype).view(
                n, k // 128 if j else k
            )
            buf = torch.empty_like(data)
            rc = pack(
                plugin.r4d_rad_relayout_i8_block,
                descriptor,
                self.rotated,
                n,
                k,
                j,
                data.data_ptr(),
                buf.data_ptr(),
            )
            if rc:
                raise ValueError(("layout", n, k, j, rc))
            self.planes.append(buf.to(self.device))
        self.fn = adapter.dense_apply
        self.fn.argtypes = [p, p, p, p, p, i, i, i, p, ct.c_int64]
        self.fn.restype = ct.c_int64

    def __call__(self, x):
        n, k = self.shape
        if (
            x.ndim != 2
            or x.size(1) != k
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.device != self.device
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError("expected device-local contiguous BF16 input")
        m = x.size(0)
        if not 0 < m <= 8192 or m * n > 128 * 1024**2:
            raise ValueError("outside bounded TP1 projection")
        gemm = (
            self.plugin.r4d_rad_gemm_i8a8_m16
            if m <= 64
            else self.plugin.r4d_rad_gemm_i8a8_tiled
        )
        q = torch.empty_like(x, dtype=torch.int8)
        scale = x.new_empty((m, k // 128), dtype=torch.float32)
        y = x.new_empty((m, n))
        ptrs = (ct.c_void_p * 6)(
            *(t.data_ptr() for t in (q, scale, *self.planes, y, x))
        )
        args = (
            self.quant,
            gemm,
            self.plugin.r4d_rad_gemm_i8a8_m16_scratch,
            torch.cuda.current_stream().cuda_stream,
            ptrs,
            m,
            n,
            k,
        )
        need = self.fn(*args, None, -1)
        if not 0 <= need <= 128 * 1024**2:
            raise ValueError(("scratch", need))
        work = x.new_empty(need, dtype=torch.uint8)
        rc = self.fn(*args, work.data_ptr(), need)
        if rc:
            raise RuntimeError(("int8", m, n, k, rc))
        return y

"""Single-GPU IQ5R expert routing. IDs are internal, already padding-masked."""

import ctypes as ct

import torch


def torch_order(ids, count):
    flat = ids.flatten().long()
    counts = flat.new_zeros(count).scatter_add_(0, flat, torch.ones_like(flat))
    offsets = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    return flat.argsort(stable=True).int(), offsets


def torch_gather(down, order, probs):
    result = torch.empty_like(down).index_copy_(0, order.long(), down)
    result = result.view(*probs.shape, -1)
    return (result.float() * probs.float().unsqueeze(-1)).sum(1).to(down.dtype)


class Transport:
    """Use the library's stable counting sort and optional inverse-slot gather."""

    def __init__(self, plugin):
        self.lib = ct.CDLL("/transport.so")
        self.plugin = plugin
        p = ct.c_void_p
        self.scatter = self.lib.scatter8
        self.scatter.argtypes = [p, p, p, p, ct.c_int, ct.c_int64]
        self.launch = plugin.r4d_rad_moe_scatter_inv
        self.scratch = plugin.r4d_rad_moe_scatter_scratch
        self.combine = self.lib.gather8
        self.combine.argtypes = [p, p, p, ct.c_int]
        self.reduce = plugin.r4d_rad_moe_gather_inv

    def order(self, ids):
        m, top = ids.shape
        if (
            top != 8
            or not 1 <= m <= 8192
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.is_cuda
        ):
            raise ValueError("expected local top-8 integer routes")
        ids = ids.int().contiguous()
        order = ids.new_empty(m * 8)
        offsets = ids.new_empty(257)
        counts = ids.new_empty(256)
        inv = ids.new_empty(m * 8)
        # One histogram of 256 int32 bins per 512 slots, checked by ABI.
        work = ids.new_empty(((m + 63) // 64, 256))
        ptrs = (ct.c_void_p * 6)(
            *(v.data_ptr() for v in (ids, order, offsets, counts, inv, work))
        )
        rc = self.scatter(
            self.launch,
            self.scratch,
            torch.cuda.current_stream().cuda_stream,
            ptrs,
            m,
            work.numel() * 4,
        )
        if rc:
            raise RuntimeError(("scatter8", rc))
        return order, offsets, inv

    def gather(self, down, inv, probs):
        m, top = probs.shape
        if not (
            1 <= m <= 8192
            and top == 8
            and inv.shape == (m * 8,)
            and inv.dtype == torch.int32
            and down.dtype == torch.bfloat16
            and down.shape == (m * 8, 2048)
            and down.is_contiguous()
            and inv.is_contiguous()
            and inv.device == probs.device == down.device
            and down.is_cuda
        ):
            raise ValueError("incompatible inverse gather")
        weights = probs.float().contiguous()
        out = down.new_empty((m, 2048))
        ptrs = (ct.c_void_p * 4)(*(v.data_ptr() for v in (down, weights, inv, out)))
        rc = self.combine(self.reduce, torch.cuda.current_stream().cuda_stream, ptrs, m)
        if rc:
            raise RuntimeError(("gather8", rc))
        return out

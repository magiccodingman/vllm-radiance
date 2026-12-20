"""Native TP1 check, only on a dedicated assigned GPU."""

import ctypes
import glob

import torch
from radiance_iqr import index
from routed import Routed
from vllm_iqr import IQ5RBlock, make_experts

torch.set_num_threads(2)
torch.manual_seed(35)
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201")
with open(glob.glob("/models/*.rad")[0], "rb") as f:
    weights = index(f)
    layer = 22
    ids = list(range(256))
    packed = Routed(
        "/build/radiance_home/kernels/libr4d.so",
        "/routed.so",
        ctypes.CDLL("/oracle.so"),
        f,
        weights,
        layer,
        ids,
    )
    block = IQ5RBlock(make_experts(packed, layer), weights, f, layer)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (1, 4, 128, 2048):
            x = torch.randn(m, 2048, dtype=torch.bfloat16, device="cuda")
            block(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = block(x)
            for _ in range(2):
                x.normal_()
                eager = block(x)
                g.replay()
                torch.testing.assert_close(out, eager, atol=0, rtol=0)
                assert out.isfinite().all() and out.abs().max() > 0
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(20):
                g.replay()
            b.record()
            b.synchronize()
            print("mlp_us", m, round(a.elapsed_time(b) * 50, 2), flush=True)

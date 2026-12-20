"""Compare the eight-way gather to PyTorch with changed graph inputs."""

import ctypes
import json

import torch
from gather8 import combine8
from iqr_transport import Transport, torch_gather, torch_order


def check(m, native):
    ids = torch.rand((m, 256), device="cuda").topk(8).indices.int()
    x = torch.randn((m * 8, 2048), dtype=torch.bfloat16, device="cuda")
    p = torch.rand_like(ids, dtype=torch.float32).softmax(-1)

    def forward(vt):
        if vt == -1:
            return torch_gather(x, torch_order(ids, 256)[0], p)
        inv = native.order(ids)[2]
        return native.gather(x, inv, p) if not vt else combine8(x, inv, p, vt)

    graphs = {}
    for vt in (-1, 0, 1, 2, 4):
        expected = forward(vt)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = forward(vt)
        graph.replay()
        assert torch.equal(out, expected)
        graphs[vt] = graph, out
    times = {v: [] for v in graphs}
    for order in (list(graphs), list(reversed(graphs))):
        for v in order:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(200):
                graphs[v][0].replay()
            b.record()
            b.synchronize()
            times[v].append(a.elapsed_time(b) * 5)
    errors = {v: 0 for v in graphs}
    original = ids.clone(), p.clone(), x.clone()
    for j in range(10):
        if j == 9:
            ids.copy_(original[0])
            p.copy_(original[1])
            x.copy_(original[2])
        elif j:
            ids.random_(0, 256)
            p.normal_()
            x.normal_()
            if j == 8:
                ids.zero_()
                p[0].zero_()
        expected = forward(-1)
        for v, (g, out) in graphs.items():
            g.replay()
            assert torch.equal(out, forward(v))
            errors[v] += int((out != expected).sum())
    print("IQGATHER", json.dumps({"m": m, "us": times, "diffs": errors}), flush=True)
    if errors[4]:
        raise AssertionError(f"four-lane gather changed {errors[4]} outputs at M={m}")


torch.manual_seed(352)
assert torch.cuda.device_count() == 1
with torch.cuda.stream(torch.cuda.Stream()):
    native = Transport(ctypes.CDLL("/build/radiance_home/kernels/libr4d.so"))
    for rows in (1, 4, 8, 16, 32, 48, 64, 80, 96):
        check(rows, native)

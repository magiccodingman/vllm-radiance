"""Match the complete gate, SwiGLU, quantization and down path on real packed weights."""

import ctypes
import glob
import json

import torch
from dense import Dense
from radiance_iqr import index
from shared_gate import SharedGate


def check(gate, down, layer, m):
    fused = SharedGate(gate, down)
    x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)

    def control(x):
        g, u = gate(x).chunk(2, -1)
        return down(torch.nn.functional.silu(g) * u)

    graphs = []
    outputs = []
    for fn in (control, fused):
        ref = fn(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = fn(x)
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        graphs.append(graph)
        outputs.append(out)
    times = [[], []]
    for idx in (0, 1, 1, 0):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(100):
            graphs[idx].replay()
        b.record()
        b.synchronize()
        times[idx].append(a.elapsed_time(b) * 10)
    errors = []
    original = x.clone()
    for data in (original, torch.randn_like(x), original):
        x.copy_(data)
        for graph, y, fn in zip(graphs, outputs, (control, fused), strict=True):
            graph.replay()
            torch.testing.assert_close(y, fn(x), rtol=0, atol=0)
        diff = outputs[1].float() - outputs[0].float()
        errors.append(
            [
                int(diff.count_nonzero()),
                float(diff.norm() / outputs[0].float().norm()),
                float(diff.abs().max()),
            ]
        )
    print(
        "IQSHARED",
        json.dumps({"layer": layer, "m": m, "us": times, "errors": errors}),
        flush=True,
    )
    assert errors[0] == errors[-1] and all(e[1] < 0.015 for e in errors)


if __name__ == "__main__":
    torch.manual_seed(350)
    assert torch.cuda.device_count() == 1
    plugin = ctypes.CDLL("/build/radiance_home/kernels/libr4d.so")
    host = ctypes.CDLL("/routed.so")
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        open(glob.glob("/models/*.rad")[0], "rb") as f,
    ):
        weights = index(f)
        for layer in (0, 22):
            gate, down = [
                Dense(plugin, host, f, weights[f"blk.{layer}.ffn_{name}_shexp.weight"])
                for name in ("gate_up", "down")
            ]
            for m in (1, 4, 8, 16, 32, 40, 64):
                check(gate, down, layer, m)

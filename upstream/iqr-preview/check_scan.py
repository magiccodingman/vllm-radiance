"""TP1 GDN scan comparison using Radiance's live KKT and chunk-scan entry points."""

import hashlib
import json

import torch

import radiance_gdn as gdn


def digest(t):
    assert torch.isfinite(t).all().item()
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def measure(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(40):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 25


@torch.inference_mode()
def run(t):
    torch.manual_seed(211 + t)
    h, hg, d = 32, 16, 128
    q, k = [
        torch.nn.functional.normalize(
            torch.randn(t, hg, d, device="cuda"), dim=-1
        ).bfloat16()
        for _ in range(2)
    ]
    v = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
    g = (-0.1 * torch.rand(t, h, device="cuda")).view(-1, 64, h).cumsum(1).view(t, h)
    beta = torch.rand_like(g)
    state = torch.randn(1, h, d, d, device="cuda") * 0.01
    cu = torch.tensor([0, t], device="cuda", dtype=torch.int32)
    a = gdn.kkt_solve(k, beta, g, cu, 1, t, h, hg)
    inputs = [i.unsqueeze(0) for i in (q, k, v, a, g, beta)]

    def call():
        return gdn.fused_prefill(*inputs, d**-0.5, state, True, cu, None)

    out, final = call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y, s = call()
    for _ in range(5):
        graph.replay()
    assert torch.equal(out, y) and torch.equal(final, s)
    times = [measure(graph.replay) for _ in range(3)]
    print(
        "SCAN",
        json.dumps(
            {
                "length": t,
                "kernel": gdn._CHUNK_SCAN.__name__,
                "input": [digest(i) for i in (*inputs, state)],
                "output": digest(y),
                "final": digest(s),
                "us": times,
            }
        ),
        flush=True,
    )


assert torch.cuda.device_count() == 1 and gdn.ENABLED
with torch.cuda.stream(torch.cuda.Stream()):
    for length in (512, 2048, 4096):
        run(length)

import os
import torch
from radiance_qsa_order import stable_membership, ordered_competitive_blocks

device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
scores = torch.zeros((8, 32768), dtype=torch.float32)
scores[:, :512] = 2
scores[0, [486, 586]] = 1
scores[1] = -torch.inf
scores[2, :2048] = torch.arange(2048) % 3
scores[3, :513] = 4
scores[4, :511] = 9
scores[4, 511] = 0
scores[4, 32767] = 1
scores[5:, 514:] = 100
counts = torch.tensor([730, 8192, 2048, 513, 32768, 512, 511, 0], dtype=torch.int32)
for rows in (1, 4, 8):
    src = torch.empty(rows, 512, dtype=torch.int32, device=device)
    values = scores[:rows].to(device).clone()
    live = counts[:rows].to(device).clone()

    def run():
        return ordered_competitive_blocks(stable_membership(src, live, values), live)

    for step in (0, 1, 0):
        n = counts[:rows].roll(step)
        s = scores[:rows].roll(step, 0).clone()
        if step:
            s[0, 400] = -3
        native = torch.full((rows, 512), -1, dtype=torch.int32)
        expected = native.clone()
        for i, length in enumerate(n.tolist()):
            if length <= 512:
                native[i,:length] = torch.arange(length).flip(0)
                expected[i] = native[i]
            else:
                v = s[i, :length]
                native[i] = length-1-v.flip(0).argsort(descending=True, stable=True)[:512]
                expected[i] = v.argsort(descending=True, stable=True)[:512].sort().values
        src.copy_(native)
        values.copy_(s)
        live.copy_(n)
        if device == "cuda":
            if not step and "graph" not in locals():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    run()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = run()
            graph.replay()
        else:
            result = run()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(src.cpu(), native, rtol=0, atol=0)
    if device == "cuda":
        del graph
    print(device, rows, "passed")

"""Compare graph replay with eager QSA ordering, or run CPU Triton interpreter."""
import os

import torch
from radiance_qsa_order import order_selection, ordered_competitive_blocks

device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
for rows in (1, 4, 8):
    original = torch.arange(512, device=device, dtype=torch.int32).flip(0).repeat(rows, 1)
    original[::2, -1] = -1
    blocks = original.clone()
    counts = torch.full((rows,), 512, device=device, dtype=torch.int32)

    def launch():
        order_selection(blocks, counts, None, False, 2048, 4, fused=True)

    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
    for step in (0, 1, 2, 0):
        blocks.copy_(original.roll(step, dims=1))
        counts.copy_((torch.arange(rows, device=device) + step) % 3 + 511)
        expected = ordered_competitive_blocks(blocks, counts)
        if device == "cuda":
            graph.replay()
        else:
            launch()
        torch.testing.assert_close(blocks, expected, rtol=0, atol=0)
    print(device, rows, "ok")

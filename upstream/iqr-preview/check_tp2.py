"""Screen the two IQ5R shards against independent unpacked projections."""
import ctypes
import glob
import os
import json

import torch
from iq5r_experts import expert
from radiance_iqr import index
from routed import Routed


def error(candidate, reference):
    value = float((candidate - reference).norm() / reference.norm())
    if not value < 0.03:
        raise ValueError(f"IQ5R relative L2 {value}")
    return value


def main():
    torch.set_num_threads(2)
    torch.manual_seed(35)
    assert torch.cuda.device_count() == 2
    pool = [*range(8), 91, 107, 140, 183]
    ops = []
    layers = []
    path, = glob.glob(os.path.join(os.getenv("IQR_RAD_DIR", "/models"), "*.rad"))
    with open(path, "rb") as f:
        weights = index(f)
        for rank in range(2):
            with torch.cuda.device(rank):
                assert torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1201")
                bank = Routed(
                    "/build/radiance_home/kernels/libr4d.so", "/routed.so",
                    ctypes.CDLL("/oracle.so"), f, weights, 22, list(range(256)),
                    workers=3, tp=2, rank=rank,
                )
                assert set(bank.protected) == set(pool[-4:])
                ops.append(bank)
                layers.append({i: expert(weights, f, 22, i, 2, rank) for i in pool})
    for m in (1, 8, 128):
        x = torch.randn(m, 2048, dtype=torch.bfloat16)
        ids = torch.tensor(pool)[torch.rand(m, len(pool)).argsort(-1)[:, :8]]
        probs = torch.rand(m, 8).softmax(-1)
        refs, outputs = [], []
        for rank, op in enumerate(ops):
            ref = torch.zeros_like(x, dtype=torch.float32)
            for i, weight in layers[rank].items():
                gate, up = (x.float() @ weight["w13_weight"].T).chunk(2, -1)
                y = (torch.nn.functional.silu(gate) * up) @ weight["w2_weight"].T
                ref += y * ((ids == i) * probs).sum(-1, keepdim=True)
            refs.append(ref)
            with torch.cuda.device(rank):
                args = [v.cuda() for v in (x, ids, probs)]
                output = op(*args).cpu().float()
                outputs.append(output)
                rel = error(output, ref)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    op(*args)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        captured = op(*args)
                    for route in (ids.flip(1), ids):
                        args[1].copy_(route)
                        expected = op(*args)
                        graph.replay()
                        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
                stream.synchronize()
                print(json.dumps(dict(rank=rank, m=m, rel=rel, replays=2)), flush=True)
        # Host sum isolates shard correctness from collective selection.
        print(json.dumps(dict(m=m, combined=error(sum(outputs), sum(refs)))), flush=True)


if __name__ == "__main__":
    main()

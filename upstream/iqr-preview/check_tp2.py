"""Screen the two IQ5R shards against independent unpacked projections."""
import ctypes
import glob
import os
import json
import tempfile
from pathlib import Path

import torch
from iq5r_experts import expert
from radiance_iqr import index
from routed import Routed


def error(candidate, reference):
    value = float((candidate - reference).norm() / reference.norm())
    if not value < 0.03:
        raise ValueError(f"IQ5R relative L2 {value}")
    return value


def worker(rank, root):
    torch.set_num_threads(2)
    torch.manual_seed(35)
    assert torch.cuda.device_count() == 2
    pool = [*range(8), 91, 107, 140, 183]
    torch.cuda.set_device(rank)
    results = {}
    path, = glob.glob(os.path.join(os.getenv("IQR_RAD_DIR", "/models"), "*.rad"))
    with open(path, "rb") as f:
        weights = index(f)
        assert torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1201")
        bank = Routed(
            "/build/radiance_home/kernels/libr4d.so", "/routed.so",
            ctypes.CDLL("/oracle.so"), f, weights, 22, list(range(256)),
            workers=3, tp=2, rank=rank,
        )
        assert set(bank.protected) == set(pool[-4:])
        op = bank
        layer = {i: expert(weights, f, 22, i, 2, rank) for i in pool}
    for m in (1, 8, 128):
        x = torch.randn(m, 2048, dtype=torch.bfloat16)
        ids = torch.tensor(pool)[torch.rand(m, len(pool)).argsort(-1)[:, :8]]
        probs = torch.rand(m, 8).softmax(-1)
        ref = torch.zeros_like(x, dtype=torch.float32)
        for i, weight in layer.items():
            gate, up = (x.float() @ weight["w13_weight"].T).chunk(2, -1)
            y = (torch.nn.functional.silu(gate) * up) @ weight["w2_weight"].T
            ref += y * ((ids == i) * probs).sum(-1, keepdim=True)
        with torch.cuda.device(rank):
            args = [v.cuda() for v in (x, ids, probs)]
            output = op(*args).cpu().float()
            results[m] = (output, ref, ids, probs, x)
            rel = error(output, ref)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                op(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = op(*args)
                # Reset the rank thread after the ROCm capture context exits.
                torch.cuda.set_device(rank)
                torch.cuda.set_stream(stream)
                for route in (ids.flip(1), ids):
                    args[1].copy_(route)
                    expected = op(*args)
                    graph.replay()
                    torch.testing.assert_close(captured, expected, atol=0, rtol=0)
            stream.synchronize()
            print(json.dumps(dict(rank=rank, m=m, rel=rel, replays=2)), flush=True)
    torch.save(results, Path(root) / f"rank{rank}.pt")


def main():
    with tempfile.TemporaryDirectory() as root:
        torch.multiprocessing.spawn(worker, (root,), nprocs=2)
        ranks = [torch.load(Path(root) / f"rank{i}.pt", weights_only=True)
                 for i in range(2)]
        for m in (1, 8, 128):
            a, b = (r[m] for r in ranks)
            for x, y in zip(a[2:], b[2:], strict=True):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
            # Host sum isolates shard correctness from collective selection.
            print(json.dumps(dict(m=m, combined=error(a[0] + b[0], a[1] + b[1]))), flush=True)


if __name__ == "__main__":
    main()

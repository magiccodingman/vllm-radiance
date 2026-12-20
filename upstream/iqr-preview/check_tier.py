"""Compare checkpoint-backed resident and host-mapped IQ5R with graph reuse."""

import ctypes
import glob
import json
import os

import torch
import vllm._custom_ops  # noqa: F401
from radiance_iqr import index
from routed import Routed


def main(rank, tp):
    assert torch.cuda.device_count() == tp
    assert torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1201")
    torch.manual_seed(913)
    torch.set_num_threads(1)
    with open(glob.glob(os.getenv("IQR_RAD_DIR", "/models") + "/*.rad")[0], "rb") as f:
        args = (
            "/build/radiance_home/kernels/libr4d.so",
            "/routed.so",
            ctypes.CDLL("/oracle.so"),
            f,
            index(f),
            22,
            list(range(256)),
        )
        resident = Routed(*args, tp=tp, rank=rank, workers=6)
        cold = set(range(64))
        mapped = Routed(*args, tp=tp, rank=rank, workers=6, cold=cold)
    print("IQHOST", sum(t.nbytes for t in mapped.storage if t.is_cpu), flush=True)
    for m in (4, 32, 256):
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        routes = torch.arange(8, device="cuda").repeat(m, 1)
        probs = torch.rand(m, 8, device="cuda").softmax(-1)
        pair = []
        for op in (resident, mapped):
            op(x, routes, probs)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                y = op(x, routes, probs)
            torch.cuda.set_device(rank)
            pair.append((g, y))
        for name, ids in [
            ("hot", routes + 64),
            ("mixed", torch.rand(m, 256, device="cuda").argsort()[:, :8]),
            (
                "protected",
                routes.new_tensor([91, 107, 140, 183, 0, 1, 64, 65]).expand(m, -1),
            ),
            ("cold", routes.clone()),
            ("evicted", routes + 110),
            ("reentry", routes.clone()),
            ("restore", routes + 64),
        ]:
            routes.copy_(ids)
            times = []
            for graph, _ in pair:
                graph.replay()
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(8):
                    graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) / 8)
            diff = int((pair[0][1] != pair[1][1]).sum())
            print(
                "IQPAIR",
                json.dumps({"rank": rank, "m": m, "name": name, "diffs": diff, "ms": times}),
                flush=True,
            )
            if diff:
                raise RuntimeError("host tier changed expert output")

    if os.getenv("IQR_STAGE"):
        from staging import pool

        pool.prepare()
        for m in (512, 2048):
            x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
            ids = torch.rand(m, 256, device="cuda").argsort()[:, :8]
            probs = torch.rand(m, 8, device="cuda").softmax(-1)
            results = []
            for op in (resident, mapped, mapped):
                if len(results) == 2:
                    op.prefetch = None
                op(x, ids, probs)
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(5):
                    y = op(x, ids, probs)
                b.record()
                b.synchronize()
                results.append((y, a.elapsed_time(b) / 5))
            diffs = [int((out != results[0][0]).sum()) for out, _ in results]
            print("IQSTAGE", m, diffs, [ms for _, ms in results], flush=True)
            assert not any(diffs) and pool.calls > 0
            mapped.prefetch = pool

    if os.getenv("IQR_MIGRATE"):
        print("IQMIGRATE", mapped.mover.stats.tolist(), flush=True)
        assert int(mapped.mover.stats[1]) >= 8


def worker(rank, tp):
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(rank, tp)


if __name__ == "__main__":
    if os.getenv("IQR_CHECK_TP") == "2":
        torch.multiprocessing.spawn(worker, (2,), nprocs=2)
    else:
        worker(0, 1)

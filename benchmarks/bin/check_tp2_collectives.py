"""Isolated dual-gfx1201 BF16 comparison. Run in the guarded research container."""
import json
import os
import statistics
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, store):
    from radiance_allreduce import RadianceAllreduce

    torch.cuda.set_device(rank)
    if torch.cuda.device_count() != 2 or not torch.cuda.get_device_properties(
        rank
    ).gcnArchName.startswith("gfx1201"):
        raise RuntimeError("expected two isolated gfx1201 devices")
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store,
                            timeout=timedelta(seconds=60))
    group = dist.new_group(backend="nccl", timeout=timedelta(seconds=60))
    try:
        ar = RadianceAllreduce(dist.group.WORLD, torch.device("cuda", rank))
        if ar.disabled or ar.ar_quant:
            raise RuntimeError("exact AR unavailable")

        def rccl(x):
            y = x.clone()
            dist.all_reduce(y, group=group)
            return y

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for rows in (1, 4, 8, 32, 64, 512, 6144):
                shape = (rows, 2048)
                x = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
                routes = {"rccl_clone": rccl, "exact": ar.custom_all_reduce}
                expected = []
                for seed in (31, 47):
                    gen = torch.Generator(device="cuda").manual_seed(seed)
                    pair = torch.randn((2, *shape), device="cuda", dtype=x.dtype, generator=gen)
                    expected.append((pair[rank], pair[0] + pair[1]))
                for fn in routes.values():
                    for value, ref in expected:
                        x.copy_(value)
                        if not torch.equal(fn(x).view(torch.int16), ref.view(torch.int16)):
                            raise RuntimeError(("eager", rank, rows))
                graphs = {}
                for name, fn in routes.items():
                    stream.synchronize()
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        out = fn(x)
                    graphs[name] = (g, out)
                    for i in (0, 1, 0):
                        value, ref = expected[i]
                        x.copy_(value)
                        g.replay()
                        if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                            raise RuntimeError(("graph", name, rank, rows, i))
                samples = {key: [] for key in routes}
                count = 100 if rows < 512 else 16
                for name in ("rccl_clone", "exact", "exact", "rccl_clone"):
                    g, out = graphs[name]
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    dist.barrier()
                    for _ in range(5):
                        g.replay()
                    start.record()
                    for _ in range(count):
                        g.replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) * 1000 / count)
                    if not torch.equal(out.view(torch.int16), expected[0][1].view(torch.int16)):
                        raise RuntimeError(("repeat", name, rank, rows))
                print(json.dumps(dict(rank=rank, rows=rows, us=samples,
                                      mean_us={k: statistics.mean(v) for k, v in samples.items()})),
                      flush=True)
                del graphs, out, g
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("RADIANCE_USE_R4D_AR_QUANT") != "0":
        raise RuntimeError("explicitly disable compressed reduction")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=("file://" + tmp + "/rendezvous",), nprocs=2)

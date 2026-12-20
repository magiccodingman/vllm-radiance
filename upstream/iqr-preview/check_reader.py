"""CPU-only direct Engram reader crossover on the same pinned RAD offsets."""

import glob
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import sysconfig
import time
from array import array

from radiance_iqr import index

sizes = (16, 128, 1024, 8192)


def run_reader(workers, depth, ring):
    import torch  # noqa: F401 - load libtorch for fs_io_C in the CPU-only container

    module = sysconfig.get_paths()["purelib"] + "/vllm/fs_io_C.abi3.so"
    spec = importlib.util.spec_from_file_location("fs_io_C", module)
    io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(io)
    backend = io.read_spans_init(workers, depth, ring)
    assert backend == ("io_uring" if ring else "pread")
    (path,) = glob.glob("/models/*.rad")
    with open(path, "rb") as f:
        w = index(f)["blk.1.ple_ngram.weight"]
        assert w.shape == (160003584, 128)
        base = w.planes[0][0]
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        for n in sizes:
            fds = array("q", [fd]) * n
            data = bytearray(n * 128)
            checksum = hashlib.sha256()
            us = []
            # All configurations use the same disjointly seeded row panels.
            for step in range(6):
                rows = sorted(
                    random.Random(n * 100 + step).sample(range(w.shape[0]), n)
                )
                offsets = array("q", (base + row * 128 for row in rows))
                start = time.perf_counter_ns()
                io.batch_read_spans(fds, offsets, 128, data)
                elapsed = (time.perf_counter_ns() - start) / 1000
                if step:
                    us.append(elapsed)
                checksum.update(data)
                if not ring:
                    with open(path, "rb") as ref:
                        assert all(
                            data[i * 128 : i * 128 + 128]
                            == os.pread(ref.fileno(), 128, offsets[i])
                            for i in [0, n // 2, n - 1]
                        )
            print(
                json.dumps(
                    {
                        "backend": backend,
                        "workers": workers,
                        "depth": depth,
                        "rows": n,
                        "us": us,
                        "sha256": checksum.hexdigest(),
                    }
                )
            )
    finally:
        os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_reader(*map(int, sys.argv[1:]))
    else:
        ref = {}
        panel = [(16, 16, 1), (4, 16, 1), (8, 16, 1), (4, 32, 1)]
        for config in [(16, 16, 0), *panel, *reversed(panel)]:
            output = subprocess.check_output(
                [sys.executable, __file__, *map(str, config)], text=True
            )
            rows = list(map(json.loads, output.splitlines()))
            assert tuple(r["rows"] for r in rows) == sizes
            for r in rows:
                assert ref.setdefault(r["rows"], r["sha256"]) == r["sha256"]
                print("IQIO", json.dumps(r), flush=True)

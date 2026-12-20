"""Read-only, direct I/O screen on a bounded sample of actual cold expert code planes."""

import argparse
import hashlib
import json
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from heat import activity
from radiance_iqr import index


def span(weight):
    start, size = weight.planes[0]
    base = start & ~4095
    count = (size + start - base + 4095) & ~4095
    if weight.encoding != 7 or count > 2**21:
        raise ValueError("bad code plane")
    return base, count, start - base, size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rad", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    with args.rad.open("rb") as f:
        weights = index(f)
    order = np.array(plan["cold_first"][:2048])
    fd = os.open(args.rad, os.O_RDONLY | os.O_DIRECT)
    tls = threading.local()

    def fetch(s):
        offset, count, skip, size = s
        if not hasattr(tls, "buf"):
            tls.buf = mmap.mmap(-1, 2**21)
        block = memoryview(tls.buf)[:count]
        if os.preadv(fd, [block], offset) != count:
            raise EOFError(s)
        return block[skip], block[skip + size - 1]

    def physical():
        with open("/proc/self/io") as f:
            return int(
                next(line for line in f if line.startswith("read_bytes:")).split()[1]
            )

    try:
        with ThreadPoolExecutor(8) as pool, args.rad.open("rb") as check:
            for name in ("coding-c8", "coding", "held"):
                hits, _ = activity(args.trace / (name + ".npz"))
                for step in (5, 17, 31, 45):
                    cold = order[hits[step, order]]
                    ops = [
                        span(weights[f"blk.{i // 256}.ffn_{k}_exps.{i % 256}.weight"])
                        for i in cold
                        for k in ("gate_up", "down")
                    ]
                    size = sum(x[1] for x in ops)
                    if size > 512 * 2**20:
                        raise ValueError("oversized wave")
                    start_bytes = physical()
                    start = time.perf_counter()
                    results = list(pool.map(fetch, ops))
                    elapsed = time.perf_counter() - start
                    read = physical() - start_bytes
                    if ops:
                        off, n, skip, length = ops[0]
                        buf = mmap.mmap(-1, n)
                        assert os.preadv(fd, [buf], off) == n
                        check.seek(off + skip)
                        assert (
                            hashlib.sha256(buf[skip : skip + length]).digest()
                            == hashlib.sha256(check.read(length)).digest()
                        )
                        buf.close()
                    print(
                        json.dumps(
                            {
                                "wave": name,
                                "step": step,
                                "cold": len(cold),
                                "aligned_bytes": size,
                                "physical_read_bytes": read,
                                "seconds": elapsed,
                                "completed": len(results),
                            }
                        ),
                        flush=True,
                    )
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()

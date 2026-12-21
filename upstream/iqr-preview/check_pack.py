"""CPU-only ordered packing comparison for real TP1 expert banks."""

import ctypes
import glob
from time import perf_counter

import torch
from iq5r_experts import pack_bank
from radiance_iqr import index

torch.set_num_threads(1)
with open(glob.glob("/models/*.rad")[0], "rb") as f:
    weights = index(f)
    host = ctypes.CDLL("/oracle.so")
    for kind in ("gate_up", "down"):
        for workers in (1, 8):
            start = perf_counter()
            bank = pack_bank(host, f, weights, 22, list(range(256)), kind, workers)
            print(kind, workers, round(perf_counter() - start, 3), flush=True)
            if workers == 1:
                ref = bank
                continue
            for a, b in zip(ref, bank, strict=True):
                assert a.keys() == b.keys()
                for key in a:
                    if key == "bf16":
                        assert torch.equal(a[key], b[key])
                    else:
                        assert a[key][0] == b[key][0] and torch.equal(
                            a[key][1], b[key][1]
                        )
            print("exact", kind, len(bank))
            del ref, bank

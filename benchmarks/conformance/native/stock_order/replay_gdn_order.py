"""Check the observed HC dot2/wave-order hypothesis against GDN BF16 bytes."""
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from reference_layer5 import KEY, bf16


def dot2_dpp(a, b):
    if len(a) != 2048 or len(b) != 2048:
        raise ValueError("wrong GDN rank-local K")
    lanes = [0.] * 32
    for lane in range(32):
        accum = 0.
        for start in range(lane * 8, 2048, 256):
            for i in range(start, start + 8, 2):
                accum = ctypes.c_float(accum + a[i] * b[i] + a[i+1] * b[i+1]).value
        lanes[lane] = accum
    for shift in (8, 4, 2, 1):
        lanes = [ctypes.c_float(v + (lanes[i-shift] if i % 16 >= shift else 0.)).value
                 for i, v in enumerate(lanes)]
    return ctypes.c_float(lanes[31] + lanes[15]).value


def main(model, captures):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    with (model / index["weight_map"][KEY]).open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        item = json.loads(file.read(length))[KEY]
    if item["dtype"] != "BF16" or item["shape"] != [2048, 4096]:
        raise ValueError("wrong checkpoint descriptor")
    weights = np.memmap(model / index["weight_map"][KEY], mode="r", dtype="<u2",
                        shape=(2048, 4096), offset=8 + length + item["data_offsets"][0])
    results = {}
    for rank, witness in enumerate((1833, 824)):
        label = f"layer5-solo-candidate0-trace-projection-"
        x = bf16(np.fromfile(captures / f"{label}input-{rank}.bin", dtype="<u2")).tolist()
        stock = np.fromfile(captures / f"{label}local-{rank}.bin", dtype="<u2")
        trial = np.asarray([dot2_dpp(x, bf16(w[rank*2048:(rank+1)*2048]).tolist())
                            for w in weights], dtype=np.float32).view(np.uint32)
        rounded = ((trial + 0x7fff + ((trial >> 16) & 1)) >> 16).astype(np.uint16)
        errors = np.flatnonzero(stock != rounded)
        fingerprint = sha256(weights[:, rank*2048:(rank+1)*2048].tobytes()).hexdigest()
        results[rank] = dict(elements=len(stock), differing=len(errors), weight=fingerprint,
                             first_indices=errors[:12].tolist(), witness=witness,
                             stock_bits=f"{stock[witness]:04x}", replay_bits=f"{rounded[witness]:04x}")
    return results


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))

"""Replay the observed skinny dot2/DPP schedule for the two retained rows."""
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


def f32(x):
    return ctypes.c_float(x).value


def bf16(x):
    bits, = struct.unpack("<I", struct.pack("<f", x))
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return struct.unpack("<f", struct.pack("<I", rounded & 0xFFFF0000))[0]


def values(data):
    return [struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            for (bits,) in struct.iter_unpack("<H", data)]


def dot2_dpp(a, b):
    if len(a) != 8192 or len(b) != 8192:
        raise ValueError("wrong observed K")
    lanes = [0.0] * 32
    for lane in range(32):
        for start in range(lane * 8, 8192, 256):
            for i in range(start, start + 8, 2):
                lanes[lane] = f32(lanes[lane] + a[i] * b[i] + a[i + 1] * b[i + 1])
    for shift in (8, 4, 2, 1):
        lanes = [f32(val + (lanes[i-shift] if i % 16 >= shift else 0))
                 for i, val in enumerate(lanes)]
    return f32(lanes[31] + lanes[15])


def main(captures):
    result = {}
    for rank in range(2):
        stem = f"indices-solo-trace-rank{rank}"
        frozen = json.loads((captures / f"{stem}.json").read_text())
        tensors = {}
        for key, want in frozen["operands"].items():
            raw = (captures / f"{stem}-{key}.bin").read_bytes()
            if sha256(raw).hexdigest() != want:
                raise ValueError("wrong replay operand")
            tensors[key] = values(raw)
        site = []
        for index, ref in zip(frozen["indices"], frozen["solo"], strict=True):
            value = dot2_dpp(tensors["activation"], tensors[f"weight-{index}"])
            site.append({"index": index, "reconstructed_fp32": value,
                         "reconstructed_bf16": bf16(value), "stock_bf16": ref,
                         "exact": bf16(value) == ref})
        result[str(rank)] = site
    return result


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))

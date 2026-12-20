"""Read-only Qwen4 IQ5R adapter. RAD v2 layout per StillDeadcode abi/rad_format.h."""

import hashlib
import json
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REVISION = "55a158458c48806f745b01dc5112ec418991bf88"
SHA256 = "d48a182a1ac7d37fa9f31e5588839794c742d21daead681effb4d3267cc5e094"
INDEX_SHA = "5143e1977c5404e70209a24d33c8f176bc52703fd5010b56d81b7346060e81c5"
SIZE = 47526395904
POOL = 14680064
ENTRY = struct.Struct("<3Q2I6q3iI5Q")
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate_up|down)_exps\.(\d+)\.weight")


@dataclass(frozen=True)
class Weight:
    shape: tuple
    encoding: int
    planes: tuple

    def read(self, f, plane, offset=0, length=None):
        start, size = self.planes[plane]
        if length is None:
            length = size - offset
        if min(offset, length) < 0 or offset + length > size:
            raise ValueError("outside plane")
        f.seek(start + offset)
        value = f.read(length)
        if len(value) != length:
            raise EOFError("short RAD read")
        return value


def index(f):
    """Authenticate the pinned metadata independently of payload verification."""
    if f.seek(0, 2) != SIZE:
        raise ValueError("incorrect file length")
    f.seek(0)
    data = f.read(POOL)
    if hashlib.sha256(data).hexdigest() != INDEX_SHA:
        raise ValueError("unknown IQ5R index")
    header = struct.unpack_from("<4sI30Q", data)
    string, _, _, _, directory, count, planes, total = header[8:16]
    result = {}
    for i in range(count):
        entry = ENTRY.unpack_from(data, directory + i * ENTRY.size)
        pos = string + entry[0]
        name = data[pos : data.index(0, pos)].decode()
        n, first, start, size = entry[14:18]
        if (
            name in result
            or first + n > total
            or not POOL <= start <= start + size <= SIZE
        ):
            raise ValueError(name)
        spans = tuple(
            struct.unpack_from("<QQ", data, planes + j * 16)
            for j in range(first, first + n)
        )
        for offset, length in spans:
            if offset % 256 or not start <= offset <= offset + length <= start + size:
                raise ValueError(name)
        result[name] = Weight(entry[5 : 5 + entry[4]], entry[3], spans)
    return result


def shard(kind, tp, rank):
    """Logical [N,K] slices. Gate and up must be partitioned independently."""
    if tp not in (1, 2) or not 0 <= rank < tp:
        raise ValueError("unsupported rank")
    lo, hi = rank * (512 // tp), (rank + 1) * (512 // tp)
    if kind == "gate_up":
        return ((lo, hi), (512 + lo, 512 + hi)), (0, 2048)
    if kind == "down":
        return ((0, 2048),), (lo, hi)
    raise ValueError(kind)


def inventory(weights):
    routes = Counter()
    for name, weight in weights.items():
        match = EXPERT.fullmatch(name)
        if not match:
            continue
        layer, kind, expert = match.groups()
        shape = (1024, 2048) if kind == "gate_up" else (2048, 512)
        if weight.shape != shape or weight.encoding not in (0, 7):
            raise ValueError(name)
        routes[int(layer), int(expert), weight.encoding] += 1
    if len(routes) != 40 * 256 or set(routes.values()) != {2}:
        raise ValueError("unpaired experts")
    return {
        "tensors": len(weights),
        "encodings": dict(Counter(w.encoding for w in weights.values())),
        "expert_pairs": dict(Counter(k[2] for k in routes)),
        "draft": sum(k.startswith("dflash.") for k in weights),
        "vision": sum(k.startswith("v.") for k in weights),
        "disk_tables": {
            k: w.planes for k, w in weights.items() if k.endswith(".ple_ngram.weight")
        },
    }


def fwht128(x):
    """Unnormalised 128-wide CPU butterfly reference."""
    if len(x) != 128 or not all(map(math.isfinite, x)):
        raise ValueError("expected 128 finite activations")
    y = list(x)
    for bit in range(7):
        step = 1 << bit
        for i in range(128):
            if not i & step:
                a, b = y[i], y[i + step]
                y[i], y[i + step] = a + b, a - b
    return y


def kv_i8(row):
    """Per-token per-head symmetric INT8 CPU candidate, with FP16 scale."""
    if len(row) != 256 or not all(map(math.isfinite, row)):
        raise ValueError("expected finite Qwen4 head")
    scale = struct.unpack(
        "<e", struct.pack("<e", min(max(map(abs, row)) / 127, 515.0))
    )[0]
    if not scale:
        return bytes(256), 0.0
    return struct.pack(
        "<256b", *(max(-127, min(127, round(v / scale))) for v in row)
    ), scale


def draft_config(f):
    """Read only draft configuration. Embedded data is never executed."""
    f.seek(0)
    data = f.read(POOL)
    if hashlib.sha256(data).hexdigest() != INDEX_SHA:
        raise ValueError("unknown IQ5R index")

    def string(offset):
        pos = 248 + offset
        return data[pos : data.index(0, pos)].decode()

    meta = {}
    for i in range(239):
        key, kind, value = struct.unpack_from("<QI4xq", data, 3838320 + i * 24)
        name = string(key)
        if name.startswith("draft.") and kind == 2:
            meta[name[6:]] = string(value)
    return {
        "architecture": meta["architectures"],
        "layers": int(meta["num_hidden_layers"]),
        "block_size": int(meta["dflash_config.block_size"]),
        "target_layer_ids": list(
            map(int, meta["dflash_config.target_layer_ids"].split())
        ),
        "selector_rank": int(meta["dflash_config.selector_rank"]),
        "selector_top_k": int(meta["dflash_config.selector_top_k"]),
    }


def ple_rows(f, weight, ids):
    """Buffered CPU reference. Read each unique row once, retaining original order."""
    if weight.encoding != 2 or weight.shape != (160003584, 128):
        raise ValueError("unsupported table")
    ids = list(ids)
    if any(type(i) is not int or not 0 <= i < weight.shape[0] for i in ids):
        raise IndexError("invalid Engram row")
    unique = {i: weight.read(f, 0, 128 * i, 128) for i in sorted(set(ids))}
    scale = struct.unpack("<H", weight.read(f, 1))[0]
    return [unique[i] for i in ids], struct.unpack(
        "<f", struct.pack("<I", scale << 16)
    )[0]


def kv_pair(k, v):
    key, ks = kv_i8(k)
    value, vs = kv_i8(v)
    return key + value + struct.pack("<ee", ks, vs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with args.checkpoint.open("rb") as f:
        receipt = inventory(index(f))
        receipt["draft_config"] = draft_config(f)
        if args.verify:
            f.seek(0)
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("checkpoint checksum")
            receipt["verified_sha256"] = SHA256
        print(json.dumps(receipt, indent=2))

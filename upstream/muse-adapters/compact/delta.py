"""Restore or pack Trial 535 against its original native INT4 model."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def header(f):
    b = f.read(8)
    n = struct.unpack("<Q", b)[0]
    if n > 64 << 20:
        raise ValueError("header too large")
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("truncated header")
    d = json.loads(raw)
    d.pop("__metadata__", None)
    return b + raw, d


NATIVE_SHA = "5a96309239365ba5189cc3a3032e94d6e5e796599368dabe01204f0a38fc8e54"
NATIVE_SIZE = 1486592152
BASE_TENSORS_SHA = "eced453a1c0d8680b73fe50988a5c45af3d42017aade159e999893f1ea9f591a"


def transform(base, src, dest, pack, size, sha):
    """The header is literal. XOR each payload byte against its named base tensor."""
    originals = {}
    for p in sorted(base.glob("model-*.safetensors")):
        with p.open("rb") as f:
            b, h = header(f)
            for k, r in h.items():
                if k in originals:
                    raise ValueError("duplicate base tensor")
                originals[k] = (p, len(b), r)
    b, h = header(src)
    digest = hashlib.sha256(b)
    base_digest = hashlib.sha256()
    dest.write(b)
    totals = {}
    cursor = 0
    for k, r in sorted(h.items(), key=lambda t: t[1]["data_offsets"][0]):
        if k not in originals:
            raise ValueError(f"missing base tensor {k}")
        p, start, old = originals[k]
        a, z = old["data_offsets"]
        i, j = r["data_offsets"]
        if (
            i != cursor
            or a < 0
            or j - i != z - a
            or j <= i
            or len(b) + j > size
            or any(old[t] != r[t] for t in ("shape", "dtype"))
        ):
            raise ValueError(f"incompatible tensor {k}")
        cursor = j
        counts = totals.setdefault(k.rsplit(".", 1)[-1], [0, 0])
        with p.open("rb") as g:
            g.seek(start + a)
            left = j - i
            while left:
                n = min(left, 4 << 20)
                x = g.read(n)
                y = src.read(n)
                if len(x) != n or len(y) != n:
                    raise ValueError("truncated tensor")
                xor = np.frombuffer(x, np.uint8) ^ np.frombuffer(y, np.uint8)
                base_digest.update(x)
                digest.update(y if pack else xor)
                dest.write(xor)
                counts[0] += n
                counts[1] += int(
                    np.count_nonzero(xor if pack else np.frombuffer(y, np.uint8))
                )
                left -= n
    if cursor + len(b) != size or src.read(1):
        raise ValueError("wrong payload length")
    if base_digest.hexdigest() != BASE_TENSORS_SHA:
        raise ValueError("wrong base tensor digest")
    if digest.hexdigest() != sha:
        raise ValueError("native adapter checksum mismatch")
    return {
        "native_sha256": digest.hexdigest(),
        "native_bytes": size,
        "total_and_changed_bytes": totals,
    }


def convert(base, source, dest, pack, size=NATIVE_SIZE, sha=NATIVE_SHA):
    if dest.exists():
        raise FileExistsError(dest)
    with source.open("rb") as f, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        with subprocess.Popen(
            ["zstd", "-q", "-T1", "-5" if pack else "-d", "-c"],
            stdin=subprocess.PIPE if pack else f,
            stdout=tmp if pack else subprocess.PIPE,
        ) as proc:
            stream = proc.stdin if pack else proc.stdout
            try:
                result = transform(
                    base,
                    f if pack else stream,
                    stream if pack else tmp,
                    pack,
                    size,
                    sha,
                )
            finally:
                stream.close()
            if proc.wait() != 0:
                raise ValueError("zstd error")
        tmp.flush()
        result["output_bytes"] = os.fstat(tmp.fileno()).st_size
        os.link(tmp.name, dest)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("pack", "restore"))
    ap.add_argument("base", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    print(
        json.dumps(
            convert(args.base, args.source, args.dest, args.action == "pack"), indent=2
        )
    )

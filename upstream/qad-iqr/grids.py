"""Read-only safetensor inspection and trained-grid preservation for Muse RAD2."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

LAYOUTS = {
    "INT4": (
        "muse_qad256",
        (
            ("_packed", "U8", "codes", 19, 1),
            ("_scale", "F16", "scale", 2, 256),
            ("_offset", "F16", "offset", 2, 256),
        ),
    ),
    "NVFP4": (
        "muse_nv16",
        (
            ("", "U8", "codes", 19, 1),
            ("_scale", "F8_E4M3", "scale", 4, 16),
            ("_scale_2", "F32", "scale.1", 1, 0),
        ),
    ),
}
VOCAB = {
    "output.weight": "lm_head.weight",
    "token_embd.weight": "model.language_model.embed_tokens.weight",
}
E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype="<f4"
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoding(kind):
    name, layout = LAYOUTS[kind]
    planes = [
        struct.pack("<24sII4q", role.encode(), dtype, 0, int(group != 0), group, 0, 0)
        for suffix, source, role, dtype, group in layout
    ]
    return (
        struct.pack("<24s24sii", name.encode(), b"", 3, 0)
        + b"".join(planes)
        + bytes(320)
    )


def e4m3(scale):
    check(np.all(scale < 127), "unsupported signed or nonfinite scale")
    expo = (scale >> 3).astype("i4")
    mant = (scale & 7).astype("f4")
    return np.where(expo == 0, mant / 512, np.ldexp(1 + mant / 8, expo - 7))


def decode(kind, packed, scales, extra):
    rows, half = packed.shape
    group = LAYOUTS[kind][1][1][-1]
    check(
        half * 2 % group == 0 and scales.shape == (rows, half * 2 // group),
        "bad group size",
    )
    q = np.stack((packed & 15, packed >> 4), -1).reshape(rows, -1, group)
    if kind == "INT4":
        check(extra.shape == scales.shape, "offset shape")
        w = (q.astype("f4") + extra.astype("f4")[:, :, None]) * scales.astype("f4")[
            :, :, None
        ]
    else:
        check(extra.size == 1 and extra.item() > 0, "invalid global scale")
        w = E2M1[q] * e4m3(scales)[:, :, None] * extra.reshape(())
    check(np.isfinite(w).all(), "non-finite weight")
    u = w.reshape(rows, -1).view("<u4")
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")


class Source:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.headers = {}

    def tensor(self, name, dtype, shape):
        path = (self.path / self.index[name]).resolve()
        check(path.parent == self.path.resolve(), "unexpected shard location")
        if path not in self.headers:
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                check(0 < n <= 100_000_000, "header length")
                self.headers[path] = (8 + n, json.loads(f.read(n)))
        start, header = self.headers[path]
        t = header[name]
        a, b = t["data_offsets"]
        dt = np.dtype({"U8": "u1", "F8_E4M3": "u1", "F16": "<f2", "F32": "<f4"}[dtype])
        check(
            t["dtype"] == dtype
            and (t["shape"] == shape or (shape == [] and t["shape"] == [1])),
            name,
        )
        check(
            0 <= a < b
            and b - a == math.prod(shape) * dt.itemsize
            and start + b <= path.stat().st_size,
            name,
        )
        return np.memmap(
            path, mode="r", offset=start + a, dtype=dt, shape=tuple(shape or [1])
        )

    def planes(self, name, rows, cols):
        kind = "INT4" if name + "_packed" in self.index else "NVFP4"
        arrays = []
        for suffix, dtype, role, _, group in LAYOUTS[kind][1]:
            check(cols % (group or 1) == 0 and cols % 2 == 0, "group alignment")
            shape = [rows, cols // (2 if group == 1 else group)] if group else []
            arrays.append(self.tensor(name + suffix, dtype, shape))
        return kind, arrays


def extract(source, dest):
    src = Source(source)
    cfg = json.loads((source / "config.json").read_text())["text_config"]
    shape = cfg["vocab_size"], cfg["hidden_size"]
    check(shape == (202048, 6656), "unsupported kernel geometry")
    dest.mkdir(exist_ok=False)
    report = {}
    for key, name in VOCAB.items():
        kind, planes = src.planes(name, *shape)
        out = dest / (key + ".bin")
        decoded = hashlib.sha256()
        with out.open("xb") as f:
            for a in planes:
                a.tofile(f)
        for i in range(0, shape[0], 512):
            decoded.update(
                decode(kind, *(a[i : i + 512] if a.ndim == 2 else a for a in planes))
            )
        report[key] = dict(
            kind=kind,
            shape=shape,
            bytes=[a.nbytes for a in planes],
            sha256=digest(out),
            decoded=decoded.hexdigest(),
        )
    check(len({r["kind"] for r in report.values()}) == 1, "mixed vocabulary format")
    (dest / "manifest.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    extract(a.source, a.dest)

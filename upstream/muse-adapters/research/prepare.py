"""Create a private BF16 work tree from the pinned INT4 decode and native overlay."""

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "qad-iqr"))
from grids import decode, digest

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
cli = argparse.ArgumentParser(description=__doc__)
for arg in ("packed", "source", "dest"):
    cli.add_argument(arg, type=Path)
args = cli.parse_args()
packed = args.packed
dest = args.dest
pins = json.loads((here / "INT4-unpacked.json").read_text())["hashes"]
assert not dest.exists() and not dest.resolve().is_relative_to(args.source.resolve())
assert (
    digest(packed) == "5a96309239365ba5189cc3a3032e94d6e5e796599368dabe01204f0a38fc8e54"
)


def header(f):
    size = struct.unpack("<Q", f.read(8))[0]
    assert 1 < size < 64000000
    return json.loads(f.read(size)), 8 + size


with packed.open("rb") as f:
    meta, ofs = header(f)


def plane(k):
    v = meta[k]
    return np.memmap(
        packed,
        dtype={"U8": "u1", "F16": "<f2"}[v["dtype"]],
        mode="r",
        shape=tuple(v["shape"]),
        offset=ofs + v["data_offsets"][0],
    )


shutil.copytree(args.source, dest)
for shard, sha in pins.items():
    assert digest(dest / shard) == sha, shard
index = json.loads((dest / "model.safetensors.index.json").read_text())["weight_map"]
keys = {
    f"model.language_model.layers.{i}.{m}.weight"
    for i in range(24, 42)
    for m in ["self_attn.o_proj", "mlp.down_proj"]
}
assert keys == {k[:-7] for k in meta if k.endswith("_packed")}
seen = set()
for p in sorted({index[k] for k in keys}):
    assert p in pins
    out = dest / p
    assert out.stat().st_nlink == 1 and not out.is_symlink()
    with out.open("r+b") as f:
        j, off = header(f)
        for k in sorted(keys & j.keys()):
            assert index[k] == p and k not in seen
            seen.add(k)
            t = j[k]
            assert t["dtype"] == "BF16"
            a, b = t["data_offsets"]
            assert 0 <= a < b <= out.stat().st_size - off
            assert b - a == 2 * t["shape"][0] * t["shape"][1]
            f.seek(a + off)
            planes = [plane(k + s) for s in ("_packed", "_scale", "_offset")]
            for i in range(0, t["shape"][0], 256):
                block = decode(
                    "INT4", *[part[i : i + 256] for part in planes]
                ).tobytes()
                assert len(block) == 2 * min(256, t["shape"][0] - i) * t["shape"][1]
                f.write(block)
            assert f.tell() == b + off
            print(k, flush=True)

assert seen == keys

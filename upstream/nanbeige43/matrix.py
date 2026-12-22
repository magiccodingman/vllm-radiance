import json
import struct
import sys
from pathlib import Path


def blocks(path):
    with open(path, "rb") as f:
        h = struct.unpack("<16Q", f.read(128))
        f.seek(h[7])
        s = f.read(h[8])
        f.seek(h[11])
        for _ in range(h[12]):
            a = struct.unpack("<3QII6q4i5Q", f.read(136))
            n = s[a[0] : s.index(0, a[0])].decode()
            yield n, a[-4], a[-3]


if __name__ == "__main__":
    for f in Path(sys.argv[1]).glob("*.rad"):
        print(f.name, [(k, size) for k, o, size in blocks(f) if k.startswith("blk.0.")])


def verify(root, kind):
    import hashlib

    rad = next(
        next(root.glob("Nanbeige4.3-3B-RAD2-*")).glob("*-" + kind + "-DFlash2.rad")
    )
    src = next(
        root.glob("Nanbeige4.3-3B-" + ("FP8-e50f*" if kind == "FP8" else "2840*"))
    )
    raw = {}
    for f in src.glob("*.safetensors"):
        with f.open("rb") as fp:
            n = int.from_bytes(fp.read(8), "little")
            for k, v in json.loads(fp.read(n)).items():
                if k == "__metadata__":
                    continue
                start, end = v["data_offsets"]
                raw[k] = (f, start + n + 8, end - start)

    def chunks(f, o, size):
        with f.open("rb") as fp:
            fp.seek(o)
            while size:
                b = fp.read(min(size, 1 << 22))
                assert b
                yield b
                size -= len(b)

    def digest(keys):
        h = hashlib.sha256()
        for k in keys:
            for b in chunks(*raw[k]):
                h.update(b)
        return h.digest()

    rules = {
        "attn_qkv": ["self_attn." + k + "_proj" for k in "qkv"],
        "attn_output": ["self_attn.o_proj"],
        "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
        "ffn_down": ["mlp.down_proj"],
    }
    count = 0
    for name, o, size in blocks(rad):
        if not name.startswith("blk.") or name.split(".")[2] not in rules:
            continue
        _, i, k, _ = name.split(".")
        keys = [f"model.layers.{i}.{j}.weight" for j in rules[k]]
        if kind == "FP8":
            keys += [key + "_scale_inv" for key in keys]
        h = hashlib.sha256()
        for b in chunks(rad, o, size):
            h.update(b)
        if h.digest() != digest(keys):
            raise ValueError(name)
        count += 1
    assert count == 88
    print(kind, count, "matched")

"""Compare all trained vocabulary values with independent BF16 conversion shards."""

from pathlib import Path
import hashlib
import json
import sys

from grids import VOCAB, check, digest


def verify(folder, vocab):
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    meta = json.loads((vocab / "manifest.json").read_text())
    for key, name in VOCAB.items():
        item = meta[key]
        check(digest(vocab / (key + ".bin")) == item["sha256"], key)
        with (folder / index[name]).open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))[name]
            a, b = header["data_offsets"]
            check(header["dtype"] == "BF16" and header["shape"] == item["shape"], name)
            f.seek(8 + n + a)
            h = hashlib.sha256()
            while a < b:
                s = f.read(min(4 << 20, b - a))
                check(s, "truncated input")
                h.update(s)
                a += len(s)
        check(item["decoded"] == h.hexdigest(), name)
        print(name, h.hexdigest(), flush=True)


if __name__ == "__main__":
    verify(*(Path(s) for s in sys.argv[1:]))

import concurrent.futures as cf
import hashlib
import json
import time
import urllib.request as u
from pathlib import Path

from meta import MODELS

if not __debug__:
    raise RuntimeError("This screen requires assertions")
CASES = [
    (3, 42),
    (11, 154),
    (21, 73),
    (36, 17),
    (38, 91),
    (39, 200),
    (3, 7),
    (11, 64),
    (21, 210),
    (36, 120),
    (38, 27),
    (39, 101),
]


def fetch(url, a, b):
    for n in range(4):
        try:
            with u.urlopen(
                u.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=45
            ) as r:
                assert r.status == 206 and r.headers["Content-Range"].startswith(
                    f"bytes {a}-{b - 1}/"
                )
                v = r.read(b - a)
                assert len(v) == b - a
                return v
        except Exception:
            if n == 3:
                raise
            time.sleep(1 + n)


def get(m):
    p = Path(m.split("/")[-1])
    rev = MODELS[m]
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    for layer, e in CASES:
        k = f"model.language_model.layers.{layer}.mlp.experts."
        keys = (
            [k + "gate_up_proj", k + "down_proj"]
            if m.startswith("Qwen/")
            else [
                i
                for i in idx
                if i.startswith(k + str(e) + ".") and ".input_scale" not in i
            ]
        )
        folder = p / f"{layer}-{e}"
        folder.mkdir(exist_ok=True)
        info = {}
        for name in keys:
            suffix = name.split("experts.")[-1]
            assert (
                "/" not in suffix
                and suffix not in ("", ".", "..")
                and "/" not in idx[name]
            )
            path = folder / suffix
            url = f"https://huggingface.co/{m}/resolve/{rev}/" + idx[name]
            if url not in headers:
                raw = fetch(url, 0, 8)
                off = 8 + int.from_bytes(raw, "little")
                assert off < 64000000
                headers[url] = (off, json.loads(fetch(url, 8, off)))
            off, h = headers[url]
            r = h[name]
            a, b = r["data_offsets"]
            shape = r["shape"]
            if m.startswith("Qwen/"):
                assert shape[0] == 256
                size = (b - a) // 256
                a += size * e
                b = a + size
                shape = shape[1:]
            if not path.exists():
                path.write_bytes(fetch(url, off + a, off + b))
            data = path.read_bytes()
            assert len(data) == b - a
            info[path.name] = [shape, r["dtype"], hashlib.sha256(data).hexdigest()]
        (folder / "info.json").write_text(json.dumps(info, indent=2))
        print(m, layer, e, len(info), flush=True)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as pool:
        list(pool.map(get, MODELS))

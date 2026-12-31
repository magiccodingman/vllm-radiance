import concurrent.futures as cf
import hashlib
import struct
import tarfile
import urllib.request as u
from pathlib import Path

if not __debug__:
    raise RuntimeError("This screen requires assertions")
rev = "437eb2d2d02eb9c031f96bc0ac5743eddf4154c3"


def grab(t):
    l, e = t
    url = f"https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians/resolve/{rev}/grams-long/experts/blk.{l}.ffn_down_exps.tar"
    names = [f"gram.r{i // 128}.blk.{l}.ffn_down_exps.{i}.bin" for i in range(256)]
    start = sorted(names).index(names[e]) * 1049600
    with u.urlopen(
        u.Request(url, headers={"Range": f"bytes={start}-{start + 1049599}"}),
        timeout=30,
    ) as r:
        assert r.status == 206
        data = r.read(1049600)
    h = tarfile.TarInfo.frombuf(data[:512], "ascii", "strict")
    assert h.name == names[e] and h.size == 1048608, (h.name, names[e])
    b = data[512 : 512 + h.size]
    magic, k, r, rows, domain, _pad = struct.unpack_from("<8sIIQII", b)
    assert magic == b"RADGRAM2" and k == 512 and r == e // 128 and rows and domain == 0
    Path("individual", h.name).write_bytes(b)
    print(hashlib.sha256(b).hexdigest(), h.name, rows, flush=True)


Path("individual").mkdir(exist_ok=True)
cases = sorted(
    {tuple(map(int, p.name.split("-")[:2])) for p in Path("inputs").glob("*-bf-down")}
)
with cf.ThreadPoolExecutor(3) as pool:
    list(pool.map(grab, cases))

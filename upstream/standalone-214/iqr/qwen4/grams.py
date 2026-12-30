import concurrent.futures as cf
import hashlib
import struct
import time
import urllib.request as u
from pathlib import Path

if not __debug__:
    raise RuntimeError("This screen requires assertions")
rev = "437eb2d2d02eb9c031f96bc0ac5743eddf4154c3"
root = (
    "https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians/resolve/"
    + rev
    + "/grams-long/"
)
Path("cal").mkdir(exist_ok=True)


def grab(name):
    f = Path("cal") / name
    for n in range(4):
        try:
            b = (
                f.read_bytes()
                if f.exists()
                else u.urlopen(root + name, timeout=60).read()
            )
            magic, k, r, rows, domain, _pad = struct.unpack_from("<8sIIQII", b)
            assert (
                magic == b"RADGRAM2"
                and len(b) == 32 + k * k * 4
                and rows
                and domain == 0
            ), (name, len(b), k, r, rows)
            if not f.exists():
                f.write_bytes(b)
            print(hashlib.sha256(b).hexdigest(), name, rows, flush=True)
            return
        except Exception:
            if n == 3:
                raise
            time.sleep(n + 1)


with cf.ThreadPoolExecutor(4) as pool:
    list(
        pool.map(
            grab,
            [
                f"gram.r{r}.blk.{l}.ffn_{p}_exps.bin"
                for l in (3, 11, 21, 36, 38, 39)
                for p in ("gate_up", "down")
                for r in (0, 1)
            ],
        )
    )

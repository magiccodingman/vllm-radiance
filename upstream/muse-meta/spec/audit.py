"""Compare the retained payloads in trusted Muse Efficient RAD2 containers."""

import hashlib
import json
import struct
import sys


def scan(path):
    with open(path, "rb") as f:
        return scan_file(path, f)


def scan_file(path, f):
    h = struct.unpack("<16Q", f.read(128))
    f.seek(h[7])
    s = f.read(h[8])
    f.seek(h[11])
    d = {}
    for _ in range(h[12]):
        a = struct.unpack("<3QII6q4i5Q", f.read(136))
        n = s[a[0] : s.index(0, a[0])].decode()
        if n in d:
            raise ValueError("duplicate weight")
        d[n] = (a[-4], a[-3])
    result = {}
    for n, (off, size) in d.items():
        if n.startswith("dflash.") and n != "dflash.draft_head.weight":
            continue
        f.seek(off)
        hh = hashlib.sha256()
        while size:
            v = f.read(min(size, 4194304))
            if not v:
                raise EOFError(n)
            hh.update(v)
            size -= len(v)
        result[n] = hh.hexdigest()
    print(
        path,
        len(result),
        hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
        flush=True,
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: audit.py BASE.rad DERIVED.rad [...]")
    base = scan(sys.argv[1])
    if len(base) != 576 or "dflash.draft_head.weight" not in base:
        sys.exit("unexpected Muse weight set")
    for arg in sys.argv[2:]:
        if scan(arg) != base:
            sys.exit(f"{arg} changed retained weights")

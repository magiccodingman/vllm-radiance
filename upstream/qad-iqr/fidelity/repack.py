import json
import os
from contextlib import ExitStack
from struct import pack

from compose import Rad, align, relocate, transfer, vocab_fingerprint
from grids import digest


def make(base, dest, patch):
    c = Rad(base)
    h = list(c.h)
    tmp = dest.with_suffix(".partial")
    assert not dest.exists() and patch.keys() <= c.items.keys()
    strings = bytearray(c.strings)

    def intern(s):
        u = s.encode() + b"\0"
        i = strings.find(u)
        if i < 0:
            i = len(strings)
            strings.extend(u)
        return i

    meta = c.b[h[9] : h[9] + 24 * h[10]]
    directory = bytearray()
    planes = bytearray()
    encs = []
    identity = {}
    with ExitStack() as stack:
        out = stack.enter_context(tmp.open("xb"))
        out.seek(h[21])
        handles = {}
        for k, old in c.items.items():
            d = patch.get(k, c)
            pos = align(out.tell())
            out.seek(pos)
            path = d.path
            r = list(d.items[k])
            assert r[4:14] == list(old[4:14]), k
            if d != c:
                r[:3] = [intern(d.string(i)) for i in r[:3]]
            enc = d.enc(r)
            first, off, n = r[15:18]
            spans = [d.plane(i) for i in range(first, first + r[14])]
            if path not in handles:
                handles[path] = stack.enter_context(path.open("rb"))
            identity[k] = [path.name, transfer(handles[path], off, n, out)]
            r[15:17] = [len(planes) // 16, pos]
            for a, b in spans:
                assert 0 <= a - off <= n - b
                planes += pack("<QQ", pos + a - off, b)
            if enc not in encs:
                encs.append(enc)
            r[3] = encs.index(enc)
            directory += pack("<3Q2I6q3iI5Q", *r)
        total = align(out.tell())
        out.truncate(total)
        h[1] = total
        h[22] = total - h[21]
        off = 248
        for j, blob, step in [
            (7, strings, 1),
            (9, meta, 24),
            (11, directory, 136),
            (13, planes, 16),
            (15, b"".join(encs), 568),
            (17, c.b[h[17] : h[17] + h[18]], 1),
        ]:
            off = (off + 7) & ~7
            assert off + len(blob) <= h[21] and len(blob) % step == 0
            if j == 17:
                blob = relocate(blob, c.h[17], off)
            h[j : j + 2] = [off, len(blob) // step]
            out.seek(off)
            out.write(blob)
            off += len(blob)
        h[19] = off
        out.seek(0)
        out.write(pack("<31Q", *h))
        out.flush()
        os.fsync(out.fileno())
    x = Rad(tmp)
    assert (
        x.meta == c.meta
        and vocab_fingerprint(x) == vocab_fingerprint(c)
        and x.items.keys() == c.items.keys()
    )
    rec = {
        "bytes": total,
        "sha256": digest(tmp),
        "weights": identity,
        "changed": sorted(patch),
    }
    tmp.rename(dest)
    dest.with_suffix(".json").write_text(json.dumps(rec, indent=2))
    print(dest, total, rec["sha256"], flush=True)

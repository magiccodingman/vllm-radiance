"""Compose a text-only Muse RAD2 using trusted same-checkpoint, same-tokenizer donors.

All alignment calculations use file bytes. Detect unsupported revisions before writing.
"""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from struct import pack, pack_into, unpack_from

from grids import VOCAB, check, digest, encoding

if not __debug__:
    raise RuntimeError("This research composer requires assertions enabled")


def transfer(f, start, size, out=None):
    h = hashlib.sha256()
    f.seek(start)
    while size:
        b = f.read(min(4 << 20, size))
        check(b, "truncated input")
        if out is not None:
            check(out.write(b) == len(b), "short write")
        h.update(b)
        size -= len(b)
    return h.hexdigest()


class Rad:
    def __init__(self, p):
        self.path = p
        with p.open("rb") as f:
            h = unpack_from("<31Q", f.read(248))
            self.h = h
            assert (
                h[0] == 0x231444152
                and h[1] == p.stat().st_size
                and 248 <= h[21] <= min(64 << 20, h[1])
            )
            f.seek(0)
            self.b = b = f.read(h[21])
        self.strings = b[h[7] : h[7] + h[8]]
        self.string = lambda o: self.strings[o : self.strings.index(0, o)].decode()
        self.items = {}
        for i in range(h[12]):
            r = unpack_from("<3Q2I6q3iI5Q", b, h[11] + i * 136)
            self.items[self.string(r[0])] = r
        self.meta = {}
        for i in range(h[10]):
            k, t, _x, val = unpack_from("<QIIQ", b, h[9] + i * 24)
            self.meta[self.string(k)] = (t, self.string(val) if t == 2 else val)

    def enc(self, r):
        a = self.h[15] + 568 * r[3]
        return self.b[a : a + 568]

    def plane(self, i):
        return unpack_from("<QQ", self.b, self.h[13] + i * 16)


def relocate(section, src, dst):
    b = bytearray(section)
    for i in range(16, 56, 8):
        a = unpack_from("<Q", b, i)[0]
        if a:
            assert src <= a < src + len(section)
            pack_into("<Q", b, i, a + dst - src)
    return b


def vocab_fingerprint(rad):
    # Compare the actual token bytes even if two carriers interned them in a
    # different order. Raw relative string indices are not portable across files.
    a, b = rad.h[17:19]
    sec = relocate(rad.b[a : a + b], a, 0)
    kind, n, _, steps, tokens, _, _, _, step = unpack_from("<4I5Q", sec)
    assert kind == 1 and n == 202048
    h = hashlib.sha256()

    def absorb(i):
        j = unpack_from("<Q", sec, i)[0]
        h.update(rad.strings[j : rad.strings.index(0, j) + 1])
        pack_into("<Q", sec, i, 0)

    absorb(88)
    for i in range(n):
        absorb(tokens + 8 * i)
    for i in range(steps):
        absorb(step + i * 32 + 8)
        absorb(step + i * 32 + 16)
    h.update(sec)
    return h.digest()


def align(size):
    return (size + 4095) & ~4095


def donor_set(low, high, carrier, keys, chosen, overrides):
    if chosen & overrides.keys() or not overrides.keys() <= keys - set(VOCAB):
        raise ValueError("ambiguous or unsupported projection override")
    for key, donor in overrides.items():
        if key not in donor.items or donor.items[key][4:14] != low.items[key][4:14]:
            raise ValueError(f"incompatible donor shape for {key}")
    return {low, high, carrier, *overrides.values()}


def compose(
    low, high, vocab, chosen, dest, draft=None, *, overrides=None, expected_sha=None
):
    overrides = {} if overrides is None else overrides
    carrier = draft or low
    meta = json.loads((vocab / "manifest.json").read_text())
    h = list(carrier.h)
    assert not any(h[20:21] + h[23:])
    keys = {
        k
        for k in low.items
        if k.startswith("blk.") or k in VOCAB or k == "output_norm.weight"
    }
    # The donor may omit the two heavy vocabulary placeholders. The packed
    # matrices are constructed from authenticated checkpoint planes instead.
    keys.update(VOCAB)
    assert len(keys) == 575 and chosen <= keys - set(VOCAB)
    tokenizer = vocab_fingerprint(low)
    donors = donor_set(low, high, carrier, keys, chosen, overrides)
    for donor in donors:
        if donor is low or donor is high or donor in overrides.values():
            assert keys - set(VOCAB) <= set(donor.items)
        assert all(donor.meta[k] == v for k, v in low.meta.items())
        assert donor.path.stat().st_size == donor.h[1]
        assert vocab_fingerprint(donor) == tokenizer
    if draft:
        aux = {k for k in carrier.items if k.startswith("dflash.")}
        assert len(aux) == 77
        keys.update(aux)
    strings = bytearray(carrier.strings)

    def intern(s):
        u = s.encode() + b"\0"
        i = strings.find(u)
        if i >= 0:
            return i
        i = len(strings)
        strings.extend(u)
        return i

    h[5] = intern("experimental trained grid - see recipe")
    h[6] = intern("qad-iqr/compose.py")
    metadata = bytearray()
    for i in range(h[10]):
        a = h[9] + 24 * i
        key = carrier.string(unpack_from("<Q", carrier.b, a)[0])
        if (key in low.meta and not key.startswith("vision_config.")) or (
            draft and key.startswith("draft.")
        ):
            metadata += carrier.b[a : a + 24]
    directory = bytearray()
    planes = bytearray()
    encs = []
    identity = {}
    tmp = dest.with_suffix(".partial")
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    with ExitStack() as stack:
        handles = {x: stack.enter_context(x.path.open("rb")) for x in donors}
        out = stack.enter_context(tmp.open("xb"))
        out.seek(h[21])
        for key in sorted(
            keys,
            key=lambda k: (
                0 if k.startswith("dflash.") else 2 if k.startswith("blk.") else 1,
                k,
            ),
        ):
            donor = (
                carrier
                if key.startswith("dflash.")
                else overrides.get(key, high if key in chosen else low)
            )
            if key in VOCAB:
                r = [
                    intern(key),
                    0,
                    0,
                    0,
                    2,
                    202048,
                    6656,
                    0,
                    0,
                    0,
                    0,
                    -1,
                    -1,
                    0,
                    3,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
                if key in low.items:
                    assert list(low.items[key][4:14]) == r[4:14]
            else:
                r = list(donor.items[key])
                if key in low.items:
                    assert r[4:14] == list(low.items[key][4:14])
                for j in range(3):
                    r[j] = intern(donor.string(r[j]))
            first, off, n = r[15:18]
            start = align(out.tell())
            out.seek(start)
            r[15:17] = [len(planes) // 16, start]
            if key in VOCAB:
                item = meta[key]
                assert list(r[5:7]) == item["shape"]
                enc = encoding(item["kind"])
                r[1] = r[2] = 0
                r[14] = 3
                r[17] = sum(item["bytes"])
                assert len(item["bytes"]) == 3
                at = start
                for size in item["bytes"]:
                    assert at % 256 == 0
                    planes += pack("<QQ", at, size)
                    at += size
                with (vocab / (key + ".bin")).open("rb") as f:
                    receipt = transfer(f, 0, r[17], out)
                    assert receipt == item["sha256"] and not f.read(1)
                identity[key] = [item["kind"], receipt]
            else:
                enc = donor.enc(donor.items[key])
                for j in range(first, first + r[14]):
                    a, b = donor.plane(j)
                    assert 0 <= a - off <= n - b
                    planes += pack("<QQ", start + a - off, b)
                identity[key] = [donor.path.name, transfer(handles[donor], off, n, out)]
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
            (9, metadata, 24),
            (11, directory, 136),
            (13, planes, 16),
            (15, b"".join(encs), 568),
            (17, carrier.b[h[17] : h[17] + h[18]], 1),
        ]:
            off = (off + 7) & ~7
            assert off + len(blob) <= h[21] and len(blob) % step == 0
            if j == 17:
                blob = relocate(blob, carrier.h[17], off)
            h[j : j + 2] = [off, len(blob) // step]
            out.seek(off)
            out.write(blob)
            off += len(blob)
        out.seek(0)
        out.write(pack("<31Q", *h))
        out.flush()
        os.fsync(out.fileno())
    obj = Rad(tmp)
    assert set(obj.items) == keys and all(
        obj.meta[k] == v
        for k, v in low.meta.items()
        if not k.startswith("vision_config.")
    )
    assert vocab_fingerprint(obj) == tokenizer
    with tmp.open("rb") as f:
        for key, r in obj.items.items():
            assert transfer(f, r[16], r[17]) == identity[key][1]
    receipt = {
        "bytes": total,
        "sha256": digest(tmp),
        "weights": identity,
        "upgraded": sorted(chosen | overrides.keys()),
    }
    if expected_sha is not None and receipt["sha256"] != expected_sha:
        raise ValueError("composed artifact differs from frozen result; kept partial")
    tmp.rename(dest)
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
    print(dest, total, receipt["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("low", type=Path)
    p.add_argument("high", type=Path)
    p.add_argument("vocab", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--selection", type=Path)
    args = p.parse_args()
    chosen = (
        set(json.loads(args.selection.read_text())["weights"])
        if args.selection
        else set()
    )
    compose(
        Rad(args.low),
        Rad(args.high),
        args.vocab,
        chosen,
        args.output,
        Rad(args.draft) if args.draft else None,
    )

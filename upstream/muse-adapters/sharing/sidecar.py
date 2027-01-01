"""Bind 36 already validated Muse replacements to a pinned base using RAD2 sidecars."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from struct import Struct, pack, unpack_from

HEADER = Struct("<31Q")
ENTRY = Struct("<3Q2I6q3iI5Q")
PLANE = Struct("<QQ")
POOL = 2 << 20
NAMES = tuple(
    f"blk.{i}.{op}.weight" for i in range(24, 42) for op in ("attn_output", "ffn_down")
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(f):
    f.seek(0)
    return hashlib.file_digest(f, "sha256").hexdigest()


class Container:
    def __init__(self, f):
        self.file = f
        self.stat = os.fstat(f.fileno())
        f.seek(0)
        h = self.h = HEADER.unpack(f.read(HEADER.size))
        require(
            h[0] == 0x231444152 and h[1] == self.stat.st_size and h[21] + h[22] == h[1],
            "RAD2 size or magic",
        )
        require(
            HEADER.size <= h[21] <= 64 << 20 and h[21] % POOL == 0,
            "invalid header extent",
        )
        f.seek(0)
        buf = self.buf = f.read(h[21])
        for i, width in [(7, 1), (9, 24), (11, ENTRY.size), (13, 16), (15, 568)]:
            require(
                HEADER.size <= h[i] <= h[21] - h[i + 1] * width, "bad metadata span"
            )
        self.strings = buf[h[7] : h[7] + h[8]]
        require(self.string(h[2]) == b"museglimmer", "expected museglimmer")
        self.entries = {}
        for i in range(h[12]):
            e = ENTRY.unpack_from(buf, h[11] + i * ENTRY.size)
            name = self.string(e[0]).decode()
            require(name not in self.entries, "duplicate weight")
            self.entries[name] = e

    def string(self, index):
        return self.strings[index : self.strings.index(0, index)]

    def weight(self, name):
        require(name in self.entries, f"missing {name}")
        e = self.entries[name]
        h = self.h
        require(e[4] == 2 and e[5] > 0 and e[6] > 0 and e[12] == -1, "bad matrix")
        require(
            e[3] < h[16] and 1 <= e[14] <= 8 and e[15] + e[14] <= h[14],
            "invalid encoding index",
        )
        enc = self.buf[h[15] + 568 * e[3] : h[15] + 568 * (e[3] + 1)]
        require(unpack_from("<i", enc, 48)[0] == e[14], "plane count mismatch")
        require(
            h[21] <= e[16] <= h[1] - e[17] and e[16] % 4096 == 0, "bad weight range"
        )
        planes = []
        for j in range(e[14]):
            pos, length = PLANE.unpack_from(self.buf, h[13] + (j + e[15]) * 16)
            require(
                0 < length and e[16] <= pos <= e[16] + e[17] - length, "bad plane range"
            )
            planes.append((pos - e[16], length))
        return e, enc, planes

    def unchanged(self):
        s = os.fstat(self.file.fileno())
        require(
            (s.st_size, s.st_ctime_ns) == (self.stat.st_size, self.stat.st_ctime_ns),
            "input changed",
        )


def layout(base, edited, base_sha, edited_sha):
    strings = bytearray(b"\0")

    def intern(raw):
        index = len(strings)
        strings.extend(raw + b"\0")
        return index

    h = [0] * 31
    h[0] = base.h[0]
    h[2:7] = [
        intern(i)
        for i in (
            b"museglimmer",
            b"Muse Trial 535",
            b"sidecar",
            b"",
            b"radiance-muse-adapters",
        )
    ]
    meta = bytearray()
    for key, value in [
        (b"sidecar.container_bytes", base.h[1]),
        (b"sidecar.container_entries", base.h[12]),
        (b"muse.base_sha256", base_sha.encode()),
        (b"muse.edited_sha256", edited_sha.encode()),
    ]:
        string = isinstance(value, bytes)
        meta += pack(
            "<QIIQ",
            intern(key),
            2 if string else 1,
            0,
            intern(value) if string else value,
        )
    directory = bytearray()
    planes = bytearray()
    encs = []
    copies = []
    cursor = POOL
    for name in NAMES:
        original, _, _ = base.weight(name)
        e, enc, parts = edited.weight(name)
        require(e[4:14] == original[4:14], f"incompatible {name}")
        r = list(e)
        for i in range(3):
            r[i] = intern(edited.string(e[i]))
        if enc not in encs:
            encs.append(enc)
        r[3] = encs.index(enc)
        r[15] = len(planes) // 16
        r[16] = cursor
        for start, length in parts:
            planes += PLANE.pack(cursor + start, length)
        copies.append((e[16], cursor, e[17]))
        directory += ENTRY.pack(*r)
        cursor = (cursor + e[17] + 4095) & ~4095
    h[1], h[21], h[22] = cursor, POOL, cursor - POOL
    head = bytearray(HEADER.size)
    for i, blob, width in [
        (7, strings, 1),
        (9, meta, 24),
        (11, directory, ENTRY.size),
        (13, planes, 16),
        (15, b"".join(encs), 568),
    ]:
        head.extend(bytes((-len(head)) % 8))
        h[i : i + 2] = [len(head), len(blob) // width]
        head.extend(blob)
    require(len(head) <= POOL, "sidecar header overflow")
    HEADER.pack_into(head, 0, *h)
    return head, copies


def bind(base_path, edited_path, dest, base_sha, edited_sha, *, expected=None):
    require(not dest.exists(), "output exists")
    with base_path.open("rb") as f, edited_path.open("rb") as g:
        base, edited = Container(f), Container(g)
        require(
            digest(f) == base_sha and digest(g) == edited_sha, "untrusted input digest"
        )
        head, copies = layout(base, edited, base_sha, edited_sha)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp) / "sidecar.rad"
            with path.open("x+b") as out:
                out.write(head)
                for src, dst, n in copies:
                    g.seek(src)
                    out.seek(dst)
                    while n:
                        block = g.read(min(4 << 20, n))
                        require(block, "short read")
                        out.write(block)
                        n -= len(block)
                out.truncate(HEADER.unpack_from(head)[1])
                out.flush()
                os.fsync(out.fileno())
                check = Container(out)
                for name in NAMES:
                    check.weight(name)
                sha = digest(out)
                require(
                    expected is None or sha == expected, "unexpected sidecar digest"
                )
            base.unchanged()
            edited.unchanged()
            os.link(path, dest)
    return sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "edited", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--base-sha256", required=True)
    p.add_argument("--edited-sha256", required=True)
    a = p.parse_args()
    print(bind(a.base, a.edited, a.output, a.base_sha256, a.edited_sha256), a.output)

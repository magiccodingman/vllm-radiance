"""Compare complete standalone RAD2 conversions, allowing only __DATE__ drift."""

import argparse
import hashlib
import os
import re
import struct
from pathlib import Path


def normalized_sha(path):
    """Read trusted local conversion results. Never modify artifact metadata."""
    with path.open("rb") as f:
        header = f.read(248)
        if len(header) != 248 or header[:8] != b"RAD1\x02\0\0\0":
            raise ValueError("expected RAD2 header")
        # abi/rad_format.h, RadFileHeader (standalone 2.14.0).
        _, size, _, _, _, _, creator, strings, length = struct.unpack_from(
            "<9Q", header
        )
        if (
            os.fstat(f.fileno()).st_size != size
            or strings < len(header)
            or strings + length > size
            or creator + 29 > length
        ):
            raise ValueError("invalid size or string offsets")
        offset = strings + creator
        f.seek(offset)
        if not re.fullmatch(
            rb"rad-convert [A-Z][a-z]{2} [ 0-9][0-9] [0-9]{4} from ", f.read(29)
        ):
            raise ValueError("unexpected converter provenance")
        h = hashlib.sha256()
        f.seek(0)
        remaining = offset + len(b"rad-convert ")
        while remaining:
            block = f.read(min(8 << 20, remaining))
            if not block:
                raise ValueError("truncated")
            h.update(block)
            remaining -= len(block)
        f.seek(11, 1)
        h.update(b"?" * 11)
        while block := f.read(8 << 20):
            h.update(block)
        if f.tell() != size:
            raise ValueError("size changed")
        return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("candidates", nargs="+", type=Path)
    args = p.parse_args()
    control = normalized_sha(args.stock)
    print(control, args.stock)
    for path in args.candidates:
        if normalized_sha(path) != control:
            raise SystemExit(f"mismatch: {path}")
        print("match", path)


if __name__ == "__main__":
    main()

"""Bundle a budget-matched text candidate with its original draft and vision."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

from compose import Rad, transfer, vocab_fingerprint
from grids import digest

from repack import make


def build(text, carrier, dest):
    header = dest.with_suffix(".text-header.xz")
    if dest.suffix != ".rad" or any(
        p.exists() for p in (dest, header, dest.with_suffix(".json"))
    ):
        raise ValueError("need a fresh destination")
    x = Rad(text)
    c = Rad(carrier)
    assert len(x.items) == 575 and len(c.items) == 1261
    assert c.items.keys() - x.items.keys() == {
        k for k in c.items if k.startswith(("v.", "dflash."))
    }
    assert vocab_fingerprint(x) == vocab_fingerprint(c)
    assert all(c.meta[k] == val for k, val in x.meta.items() if k in c.meta)
    ref = json.loads(text.with_suffix(".json").read_text())
    assert ref["bytes"] == text.stat().st_size
    make(carrier, dest, dict.fromkeys(x.items, x))
    z = Rad(dest)
    assert dest.stat().st_size == carrier.stat().st_size
    rec = json.loads(dest.with_suffix(".json").read_text())
    with lzma.open(header, "xb") as f:
        f.write(x.b[: x.h[21]])
    h = hashlib.sha256(lzma.decompress(header.read_bytes()))
    cursor = x.h[21]
    with dest.open("rb") as f:
        for key, r in sorted(x.items.items(), key=lambda item: item[1][16]):
            q = z.items[key]
            assert x.enc(r) == z.enc(q) and r[17] == q[17] and cursor <= r[16]
            h.update(bytes(r[16] - cursor))
            f.seek(q[16])
            cursor = r[16] + r[17]
            n = r[17]
            while n:
                part = f.read(min(n, 4 << 20))
                assert part
                h.update(part)
                n -= len(part)
        h.update(bytes(x.h[1] - cursor))
        for key in c.items.keys() - x.items.keys():
            r, q = c.items[key], z.items[key]
            assert c.enc(r) == z.enc(q) and r[17] == q[17]
            assert transfer(f, q[16], q[17]) == rec["weights"][key][1]
    assert h.hexdigest() == ref["sha256"]
    rec.update(
        carrier=carrier.name,
        carrier_sha256=digest(carrier),
        target=text.name,
        recovered_sha256=h.hexdigest(),
        target_bytes=x.h[1],
        header_sha256=digest(header),
    )
    dest.with_suffix(".json").write_text(json.dumps(rec, indent=2))
    print("verified", dest.name, rec["bytes"], rec["sha256"], h.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("text", "carrier", "dest"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    build(a.text, a.carrier, a.dest)

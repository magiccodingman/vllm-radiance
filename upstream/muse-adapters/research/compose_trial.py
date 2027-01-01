"""Recreate the three text-only trials and their distribution payloads."""

import argparse
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
qad = here.parents[1] / "qad-iqr"
sys.path[:0] = [str(here.parent / "sharing"), str(qad), str(qad / "fidelity")]
from compose import Rad
from grids import digest
from repack import make
from sidecar import NAMES, bind, require

BUNDLE = "3f5b3d8816b95a0a9de8159a41d94d4a6cec71d630cbd8c4305870f8e19c3c6e"
TEXT = "3307f48b941c0ff41cd1f16ea423e3f408c52e5b1486d575dfcacc998a9bc9c0"
OLD = "acfa87287b5dfd0ab2463330fb12438ba5db27d002fdd8b5bb5de94c6aa74085"


def build(bundle, text, old, complement, expected, dest):
    require(digest(text) == TEXT and digest(complement) == expected, "unexpected input")
    dest.mkdir()
    legacy = dest / "legacy.rad"
    print("legacy", bind(bundle, old, legacy, BUNDLE, OLD))
    prior = Rad(legacy)
    new = Rad(complement)
    for tag, bits in [("legacy", None), ("high", 5), ("compact", 4)]:
        selected = {}
        for name in NAMES:
            source = prior
            if bits and ".ffn_down." in name:
                code = f"codes=u{bits}"
                if code not in prior.string(prior.items[name][2]).split(","):
                    source = new
                require(code in source.string(source.items[name][2]).split(","), name)
            selected[name] = source
        candidate = dest / f"price-{tag}.rad"
        make(text, candidate, selected)
        if bits:
            print(
                tag,
                bind(bundle, candidate, dest / f"{tag}.rad", BUNDLE, digest(candidate)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "text", "old", "complement", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--complement-sha256", required=True)
    a = p.parse_args()
    build(a.bundle, a.text, a.old, a.complement, a.complement_sha256, a.dest)

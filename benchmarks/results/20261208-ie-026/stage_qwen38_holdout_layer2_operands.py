"""Reuse the sealed layer-one capture while retaining current recurrence helpers."""

import argparse
from hashlib import sha256
from pathlib import Path


CURRENT = "ca596b6a008dfd8286ff4dc2b0d162014eac8302c2c16297aa0152e5c6792bac"
COLLECTOR = "9387aaa6dfe6f88b895f9d5ea7a94c98f2dd4c6a02c3e57afef4e0c19a149660"


def stage(current, collector, layer=2):
    if layer not in (2, 4, 5, 6, 8):
        raise ValueError("unsupported held-out convolution layer")
    artifacts = [path.read_bytes() for path in (current, collector)]
    if [sha256(value).hexdigest() for value in artifacts] != [CURRENT, COLLECTOR]:
        raise ValueError("convolution observer source drift")
    base, prior = [value.decode() for value in artifacts]
    if prior.count('frame["layer"] == 1') != 4:
        raise ValueError("unexpected capture ownership anchors")
    source = prior.replace('frame["layer"] == 1', f'frame["layer"] == {layer}')
    source += "\n\n" + base[base.index("def snapshot("):]
    compile(source, str(current), "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("collector", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8), default=2)
    print(stage(**vars(parser.parse_args())), end="")

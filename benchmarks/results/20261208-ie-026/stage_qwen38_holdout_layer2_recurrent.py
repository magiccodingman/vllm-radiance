"""Select a held-out layer in the existing bounded native verifier recurrence observer."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace


SOURCE = "90d7119fe9d39809654421d0ff92b2d5ed5852bd12a719787dd20949d067866c"


def stage(source, layer=2):
    if layer not in (2, 4, 5, 6, 8):
        raise ValueError("unsupported held-out recurrence layer")
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out verifier source drifted")
    old = 'frame.get("layer") == 1 and frame["positions"] == [12, 13, 14, 15]'
    text = replace(raw.decode(), old, old.replace('== 1', f'== {layer}'))
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8), default=2)
    print(stage(**vars(parser.parse_args())), end="")

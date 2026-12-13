"""Select a held-out layer in the existing bounded native verifier recurrence observer."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace


SOURCE = "90d7119fe9d39809654421d0ff92b2d5ed5852bd12a719787dd20949d067866c"


def stage(source, layer=2):
    if layer not in (2, 4, 5, 6, 8, 9, 10):
        raise ValueError("unsupported held-out recurrence layer")
    raw = source.read_bytes()
    pin = "8289e8fc77ec99f7d41216eacf252d8524bb0776f5469bb0decc0276762ad7f3" if layer in (9, 10) else SOURCE
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out verifier source drifted")
    previous = 8 if layer in (9, 10) else 1
    anchor = 'frame.get("layer") == {} and frame["positions"] == [12, 13, 14, 15]'
    text = replace(raw.decode(), anchor.format(previous), anchor.format(layer))
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8, 9, 10), default=2)
    print(stage(**vars(parser.parse_args())), end="")

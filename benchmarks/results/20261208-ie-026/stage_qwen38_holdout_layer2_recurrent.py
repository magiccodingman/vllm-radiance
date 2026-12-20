"""Select a held-out layer in the existing bounded native verifier recurrence observer."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace


SOURCE = "90d7119fe9d39809654421d0ff92b2d5ed5852bd12a719787dd20949d067866c"


def stage(source, layer=2):
    if layer not in (2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17):
        raise ValueError("unsupported held-out recurrence layer")
    raw = source.read_bytes()
    pin, previous = {
        9: ("8289e8fc77ec99f7d41216eacf252d8524bb0776f5469bb0decc0276762ad7f3", 8),
        10: ("8289e8fc77ec99f7d41216eacf252d8524bb0776f5469bb0decc0276762ad7f3", 8),
        12: ("1319b4412889ef8452f866747bd53ca7116aeb6b3913aa9221232b8960f376e3", 10),
        13: ("29b4a00b42e1365ed58299f3232b49fdcc3c2118bf79a46c3b62613d5bd24a15", 12),
        16: ("2f9ac371522dea43b900367101c169183efffb052dd4c82a8c62e33bf1b0415c", 13),
        17: ("0fc69afc064925470126f7681190d4be3f3a61cb820c77d4961d3419e9750819", 16),
        14: ("2f9ac371522dea43b900367101c169183efffb052dd4c82a8c62e33bf1b0415c", 13),
    }.get(layer, (SOURCE, 1))
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out verifier source drifted")
    anchor = 'frame.get("layer") == {} and frame["positions"] == [12, 13, 14, 15]'
    text = replace(raw.decode(), anchor.format(previous), anchor.format(layer))
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17), default=2)
    print(stage(**vars(parser.parse_args())), end="")

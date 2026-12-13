"""Extend the sealed single-row convolution repair to the held-out layer-two site."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_conv_live import contract
from stage_qwen38_holdout_recurrent import replace


SOURCE = "f0907d54890794420bae119f36c96c2f3bdbf13165d4cd843d2945988d2246d3"


def stage(source, capture, replay):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out serial joint source drifted")
    text = raw.decode()
    prefix = "            expected = "
    suffix = '[frame["layer"]][rank]'
    old, = (line for line in text.splitlines() if line.startswith(prefix) and line.endswith(suffix))
    refs = ast.literal_eval(old.removeprefix(prefix).removesuffix(suffix))
    if set(refs) != {0, 1}:
        raise ValueError("prior convolution sites drifted")
    refs[2] = contract(capture, replay, layer=2)
    text = replace(text, old, prefix + repr(refs) + suffix)
    text = replace(text, 'frame["layer"] in (0, 1) and frame["positions"] == [12]',
                   'frame["layer"] in (0, 1, 2) and frame["positions"] == [12]')
    # Observe the new recurrence boundary without extending the layer 0/1 substitutions.
    text = replace(text, 'frame.get("layer") == 1 and frame["states"].get("heldout_conv_applied")',
                   'frame.get("layer") == 2 and frame["states"].get("heldout_conv_applied")')
    ast.parse(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "replay"):
        parser.add_argument(name, type=Path)
    print(stage(**vars(parser.parse_args())), end="")

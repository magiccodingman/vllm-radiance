"""Extend the sealed single-row convolution repair to the authenticated held-out site."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_conv_live import contract
from stage_qwen38_holdout_recurrent import replace


SOURCES = {
    17: ("f50ddc1750d9f4da92d6b1c95d512e055abc78497a75c234502e1fe3dbda3f72",
         (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16), 16),
    16: ("67586ebe7414965024d86026289e44d15eae7d50b3810597a61dad3b496e77c1",
         (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14), 14),
    14: ("596bc8866ddff9a19c5be6c81d8ad3b7d6241dd1b2b8176016ee57d9cc01ac76", (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13), 13),
    13: ("e4f2fd0775b33225c77edd6cc64230b6b90aab03faaebe5d2f6e526252429cdd", (0, 1, 2, 4, 5, 6, 8, 9, 10, 12), 12),
    12: ("5e143b43d1b843bbb027c5761678588a5f34911e37417012dac8041be7f70873", (0, 1, 2, 4, 5, 6, 8, 9, 10), 10),
    10: ("5ffbed0f3d8acc452e013e0b12dacd741cb89272aba26f00f09bd890d1f7ab81", (0, 1, 2, 4, 5, 6, 8, 9), 9),
    9: ("9779b8c3a7b7a52402a8a992eed086c407b43dd4f6e074fd76577fce52dae043", (0, 1, 2, 4, 5, 6, 8), 8),
    2: ("f0907d54890794420bae119f36c96c2f3bdbf13165d4cd843d2945988d2246d3", (0, 1), 1),
    8: ("50ee862888a4fc8738e7c85c968a7279ca9c129003aef08f445dc7aa73614103", (0, 1, 2, 4, 5, 6), 6),
    6: ("0850d77083c5a30476ebb19e0e30a61d15a6dc7514cc2d4e0d73ebb8c017a4c8", (0, 1, 2, 4, 5), 5),
    5: ("e985ac764705d609aabcc1dd150c7f2a32effd4a6c8cd2fac462b2f4ebfeab18", (0, 1, 2, 4), 4),
    4: ("3ba4aaf60096148309093a58db4b1f1ab0139010563bc077a7d46dd2c9e82693", (0, 1, 2), 2),
}


def stage(source, capture, replay, layer=2, *, verifier=None):
    if layer not in SOURCES:
        raise ValueError("unsupported held-out convolution layer")
    pin, previous, previous_capture = SOURCES[layer]
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out serial joint source drifted")
    text = raw.decode()
    prefix = "            expected = "
    suffix = '[frame["layer"]][rank]'
    old, = (line for line in text.splitlines() if line.startswith(prefix) and line.endswith(suffix))
    refs = ast.literal_eval(old.removeprefix(prefix).removesuffix(suffix))
    if set(refs) != set(previous):
        raise ValueError("prior convolution sites drifted")
    refs[layer] = contract(capture, replay, layer=layer, verifier=verifier)
    text = replace(text, old, prefix + repr(refs) + suffix)
    serial_scope = 'frame["layer"] in {} and frame["positions"] == [12]'
    text = replace(text, serial_scope.format(previous), serial_scope.format((*previous, layer)))
    # Capture native serial recurrence at the new site after applying convolution only.
    recurrence_scope = 'frame.get("layer") == {} and frame["states"].get("heldout_conv_applied")'
    text = replace(text, recurrence_scope.format(previous_capture), recurrence_scope.format(layer))
    ast.parse(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "replay"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verifier", type=Path)
    parser.add_argument("--layer", type=int, choices=tuple(SOURCES), default=2)
    print(stage(**vars(parser.parse_args())), end="")

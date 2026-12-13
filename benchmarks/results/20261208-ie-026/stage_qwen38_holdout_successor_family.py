"""Observe a bounded successor cohort after the held-out layer-five repair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace


PINS = {
    "control": "f5af0e609b34763a7cfccd7c1d4856e7afc4885df6caecac0925539a5279018b",
    "mtp": "52e45c5b586068e220c35b114df073032bf60e7bbcad10075a53e22dd290344f",
}
LAYERS = (6, 8, 9, 10)


def stage(source, mode, config):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != PINS[mode]:
        raise ValueError("held-out successor source drifted")
    model = json.loads(config.read_text())
    descriptor = model.get("text_config", model)
    if any(descriptor["layer_types"][layer] != "linear_attention" for layer in LAYERS):
        raise ValueError("held-out successor layer inventory drifted")
    old = "observed_layers = (0, *(1, 2, 4, 5)) if step == 1 else (0,)"
    text = replace(raw.decode(), old, f"observed_layers = (0, 1, 2, 4, 5, *{LAYERS!r}) if step == 1 else (0,)")
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mode", choices=tuple(PINS))
    parser.add_argument("config", type=Path)
    print(stage(**vars(parser.parse_args())), end="")

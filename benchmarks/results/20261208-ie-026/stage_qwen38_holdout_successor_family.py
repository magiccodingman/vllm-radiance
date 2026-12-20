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


POST_LAYER11 = {
    "control": (
        "2794ff8b5aa1371c18cde2773c39ae1fe78a84e763c0e96c186c538375667fdb",
        "(0, 1, 2, 4, 5, *(6, 8, 9, 10))",
    ),
    "mtp": (
        "7ab654c33f676a7e10453336e2baec92c49e4fa2b0ff5375c0c21dd205edf163",
        "(0, 1, 2, 4, 5, 8, 9, 10)",
    ),
}


POST_LAYER15 = {
    "control": (
        "cee83d1d47320a74164bea1465c0a54e8524d37b217842f5def06e39a34d358a",
        "(*(0, 1, 2, 4, 5, *(6, 8, 9, 10)), *(12, 13, 14))",
    ),
    "mtp": (
        "2ff6245afb3ed2faa678674838757a43634be9678e1082b31eb03f22852a3678",
        "(*(0, 1, 2, 4, 5, 8, 9, 10), *(12, 13, 14))",
    ),
}


PRIVATE_CAPTURE_PIN = "732f73670c2831fcbaa34179574585962b18a20bb0722c80c3bda0bba6a70fa8"


def stage_private_capture(source, config, *, after_layer15=False, after_layer16=False):
    """Reuse the authenticated, bounded convolution observer for the next cohort."""
    raw = source.read_bytes()
    pin, prior, layers = (
        ("21251753f3f48eec4dd26874e2a03dc7f545135e3d918933ee8cf0e7ec047c7d", (16,), (17,))
        if after_layer16 else
        ("47457345ac7fa28ba96a16350a6bf45bcb1cf87d8e4138398812e7abde409ca3",
         (12, 13, 14), (16,))
        if after_layer15 else (PRIVATE_CAPTURE_PIN, (9, 10), (12, 13, 14))
    )
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out private convolution source drifted")
    validate_layers(config, layers)
    selector = f'frame["layer"] in {prior!r}'
    text = raw.decode()
    if text.count(selector) != 4:
        raise ValueError("private convolution capture selectors drifted")
    text = text.replace(selector, f'frame["layer"] in {layers!r}')
    compile(text, str(source), "exec")
    return text


def validate_layers(config, layers):
    model = json.loads(config.read_text())
    descriptor = model.get("text_config", model)
    if any(descriptor["layer_types"][layer] != "linear_attention" for layer in layers):
        raise ValueError("held-out successor layer inventory drifted")


def stage(source, mode, config, after_layer11=False, *, after_layer15=False):
    raw = source.read_bytes()
    if after_layer15:
        layers = (16, 17, 18)
        pin, prior = POST_LAYER15[mode]
    elif after_layer11:
        layers = (12, 13, 14)
        pin, prior = POST_LAYER11[mode]
    else:
        layers = LAYERS
        pin, prior = PINS[mode], "(0, *(1, 2, 4, 5))"
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out successor source drifted")
    validate_layers(config, layers)
    anchor = "observed_layers = {} if step == 1 else (0,)"
    extended = f"(*{prior}, *{layers!r})" if after_layer11 or after_layer15 else f"(0, 1, 2, 4, 5, *{layers!r})"
    text = replace(raw.decode(), anchor.format(prior), anchor.format(extended))
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mode", choices=tuple(PINS))
    parser.add_argument("config", type=Path)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--after-layer11", action="store_true")
    cohort.add_argument("--after-layer15", action="store_true")
    cohort.add_argument("--after-layer16", action="store_true")
    parser.add_argument("--private-capture", action="store_true")
    args = parser.parse_args()
    if args.private_capture:
        if not (args.after_layer11 or args.after_layer15 or args.after_layer16):
            parser.error("--private-capture requires a successor cohort")
        print(stage_private_capture(args.source, args.config, after_layer15=args.after_layer15,
                                    after_layer16=args.after_layer16), end="")
    else:
        if args.after_layer16:
            parser.error("--after-layer16 requires --private-capture")
        print(stage(args.source, args.mode, args.config, args.after_layer11,
                    after_layer15=args.after_layer15), end="")

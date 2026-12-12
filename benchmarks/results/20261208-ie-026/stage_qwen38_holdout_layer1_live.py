"""Apply the verified layer-one convolution and capture its live recurrent boundary."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_conv_live import contract
from stage_qwen38_holdout_recurrent import replace, stage as capture_recurrence

PINS = {
    "ie026_gdn_boundary.py": "37540c44a60e84b4b8a9bed411c4d6ee2fb6b92673cb4329f7ece1813f744a21",
    "qwen_gdn_linear_attn.py": "7a2b24baa8493a0203ee09e25a38637fd5a3a88149a467eccade1daebceac6a1",
    "radiance_gdn_observed.py": "6fb48b97da57a4418201f52819422444e732d24d63a7bc9f38a188bb660620d0",
}


def stage(target, tools, capture, replay):
    for name, pin in PINS.items():
        if sha256((target / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"layer-one family source drift: {name}")
    source = target / "qwen_gdn_linear_attn.py"
    text = source.read_text()
    matches = [line for line in text.splitlines() if line.startswith("            expected = {")
               and line.endswith("}[rank]")]
    old, = matches
    refs = {0: ast.literal_eval(old.removeprefix("            expected = ").removesuffix("[rank]")),
            1: contract(capture, replay, layer=1)}
    text = replace(text, old, f'            expected = {refs!r}[frame["layer"]][rank]')
    text = replace(text, 'frame["layer"] == 0 and frame["positions"] == [12]',
                   'frame["layer"] in (0, 1) and frame["positions"] == [12]')
    text = replace(text, '        if frame is not None and frame["states"].get("heldout_conv_applied") is True:\n',
                   '        if (frame is not None and frame["layer"] == 0\n'
                   '                and frame["states"].get("heldout_conv_applied") is True):\n')
    compile(text, str(source), "exec")
    source.write_text(text)
    pins = dict(PINS, **{source.name: sha256(source.read_bytes()).hexdigest()})
    capture_recurrence(target, tools, pins=pins, layer=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "tools", "capture", "replay"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))

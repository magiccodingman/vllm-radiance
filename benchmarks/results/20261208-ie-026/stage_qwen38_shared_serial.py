"""Stage the repository serial GDN route in an authenticated serving observer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

REFERENCE = "110f90090b150ffc80db27fb7374affc2004020ef85a624ac723648b6a73421a"
COHORTS = (
    (16, 17, 18),
    (16, 17, 18, 20, 21, 22),
    (16, 17, 18, 20, 21, 22, 24, 25, 26),
    (16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30),
    (16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34),
    (16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38),
)
TAIL_COHORT = COHORTS[-1] + (
    40, 41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62,
)
CHECKPOINT_CONFIG = "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"
OBSERVER = "0fc69afc064925470126f7681190d4be3f3a61cb820c77d4961d3419e9750819"


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"source drift: {path.name}")
    return raw.decode()


def between(text, begin, end):
    start = text.index(begin)
    return text[start:text.index(end, start)]


def stage(candidate, observer, config=None, *, layers=(16, 17, 18)):
    if layers not in COHORTS and layers != TAIL_COHORT:
        raise ValueError("unsupported held-out GDN cohort")
    if config is not None:
        if layers == TAIL_COHORT:
            pinned(config, CHECKPOINT_CONFIG)
        model = json.loads(config.read_bytes())
        descriptor = model.get("text_config", model)
        if any(descriptor["layer_types"][layer] != "linear_attention" for layer in layers):
            raise ValueError("GDN cohort does not match the checkpoint layer inventory")
    elif layers != (16, 17, 18):
        raise ValueError("expanded GDN cohort requires pinned checkpoint config")
    src, observed = pinned(candidate, REFERENCE), pinned(observer, OBSERVER)
    marker = '    if have_spec and not have_prefill and md.num_decodes == 0:'
    branch = between(src, '    if (SERIAL_VERIFY and PATHS', marker)
    branch = replace(branch, '    if (SERIAL_VERIFY', '''    from ie026_gdn_boundary import active as serial_frame
    frame = serial_frame(self.prefix)
    if (frame is not None and frame["layer"] in (16, 17, 18)
            and frame["positions"] == [12] and SERIAL_VERIFY''')
    branch = replace(branch, "(16, 17, 18)", repr(layers))
    observed = replace(observed, marker, branch + marker)
    helper = between(src, 'def _serial_verify_slot(', 'def forward_core_fused(')
    marker = 'def forward_core_fused('
    observed = replace(observed, marker, helper + marker)
    marker = '    # ---- speculative decode: every token is a candidate of a spec sequence'
    branch = between(src, '    if kind == "serial-verify":', marker)
    branch = replace(branch, '        q, k, v = conv_update(', '''        from ie026_gdn_boundary import active, history, rows, states
        frame = active(self.prefix)
        states(self.prefix, "serial_verify", conv_state, ssm_state, sidx, accepted)
        history(self.prefix, conv_state, mixed_qkv, conv_w, self.conv1d.bias, int(sidx[0]), 1, 0, 1)
        q, k, v = conv_update(''')
    branch = replace(branch, '        _first(kind)', '''        rows(self.prefix, "convolution_split", q, k, v)
        frame["states"]["shared_serial_verify_applied"] = True
        _first(kind)''')
    observed = replace(observed, marker, branch + marker)
    compile(observed, str(observer), "exec")
    return 'SERIAL_VERIFY = True\n' + observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("observer", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=(16, 17, 18))
    args = parser.parse_args()
    print(stage(args.candidate, args.observer, args.config, layers=tuple(args.layers)), end="")

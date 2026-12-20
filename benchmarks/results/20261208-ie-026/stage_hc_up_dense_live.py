"""Install the research call only on the frozen pre-layer-two combine hook."""

import argparse
from hashlib import sha256
from pathlib import Path


MODEL = "09036267ee7e4648256b1a5b8a3fa6a08662746bb2b8e39aceeed8989dd10429"
HC = "92b489e588d18abe9e746603ec27b8bae26a6b2501d100b67efb859eed417bf4"
ANCHOR = '            observe_mlp_mix_history("up", gate, mlp_history_positions, layer=mlp_history_layer)\n'
HOOK = '''            if mlp_history_layer == 2:
                from hc_up_dense_live import apply_layer2_attention
                apply_layer2_attention(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions)
'''


def stage(model, source):
    if (sha256(model).hexdigest() != MODEL or sha256(source).hexdigest() != HC):
        raise ValueError("dense HC-up requires the exact pre-replacement model and combine hook")
    text = source.decode()
    if text.count(ANCHOR) != 1:
        raise ValueError("ambiguous HC-up hook")
    out = text.replace(ANCHOR, ANCHOR + HOOK)
    compile(out, "hyperconnection.py", "exec")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "source", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = stage(args.model.read_bytes(), args.source.read_bytes())
    with args.output.open("x") as output:
        output.write(result)

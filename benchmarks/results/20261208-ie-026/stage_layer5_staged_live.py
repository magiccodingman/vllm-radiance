"""Stage the opt-in layer-five attention diagnostic on the frozen combine hook."""

import argparse
from hashlib import sha256
from pathlib import Path

ATTENTION_STAGED = "f4defdb566d158a903be67b48633477b9560fd826e9d00ec738075d654218d85"
SOURCE = "eed3eb4039c483b031bdc859e05a335274e86457358c416b085356ba52ece307"
ANCHOR = '            observe_mlp_mix_history("up", gate, mlp_history_positions, layer=mlp_history_layer, site=history_site)\n'
HOOK = '''            if mlp_history_layer == 5 and history_site == "attention":
                from layer5_staged_live import apply
                apply(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions)
'''


def stage(raw, *, mlp=False):
    expected = ATTENTION_STAGED if mlp else SOURCE
    if sha256(raw).hexdigest() != expected:
        raise ValueError("layer-five trial requires the frozen HyperConnection source")
    source = raw.decode()
    if source.count(ANCHOR) != 1:
        raise ValueError("layer-five attention anchor is ambiguous")
    if mlp:
        if source.count(HOOK) != 1:
            raise ValueError("existing attention diagnostic anchor changed")
        mlp_hook = HOOK.replace('history_site == "attention"', 'history_site == "mlp"').replace(
            "mlp_history_positions)", 'mlp_history_positions, site="mlp")'
        )
        result = source.replace(HOOK, HOOK + mlp_hook)
    else:
        result = source.replace(ANCHOR, ANCHOR + HOOK)
    compile(result, "hyperconnection.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--mlp", action="store_true")
    args = parser.parse_args()
    result = stage(args.source.read_bytes(), mlp=args.mlp)
    with args.destination.open("x") as output:
        output.write(result)

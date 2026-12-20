"""Stage an optional read-only shadow at the observed HC combine-up boundary."""

import argparse
from pathlib import Path


ANCHOR = '''            from ie026_qwen4_prefill_boundary import observe_mlp_mix_history
            observe_mlp_mix_history("up", gate, mlp_history_positions, layer=mlp_history_layer, site=history_site)
'''
HOOK = '''            from os import getenv as shadow_env
            if shadow_env("RADIANCE_DIAGNOSTIC_HC_UP_SHADOW"):
                from hc_up_partitioned_shadow import shadow
                shadow(mlp_history_layer, history_site, lowrank, gate,
                       self.input_mix_weight_up.weight, mlp_history_positions)
'''


def stage(source):
    if source.count(ANCHOR) != 1 or HOOK in source:
        raise ValueError("HC-up shadow requires exactly one unmodified post-stock combine anchor")
    result = source.replace(ANCHOR, ANCHOR + HOOK)
    compile(result, "hyperconnection.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_text())
    with args.destination.open("x") as out:
        out.write(result)

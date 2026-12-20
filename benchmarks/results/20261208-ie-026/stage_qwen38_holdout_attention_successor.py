"""Observe held-out attention without running paged replay in the serial arm."""
import argparse
from hashlib import sha256
from pathlib import Path
from textwrap import dedent, indent

from stage_qwen38_committed_attention import ATTENTION_HOOKS, CACHE_HOOK
from stage_qwen38_holdout_recurrent import replace


OBSERVERS = {
    7: (
        "observe_successor_attention",
        "bf4ada27969dee2e5c52b069b9e5a9744eb2e06b2c69506a8d8fc50e832519ca",
        "52e45c5b586068e220c35b114df073032bf60e7bbcad10075a53e22dd290344f",
    ),
    11: (
        "observe_layer_eleven_attention",
        "d57fbf0e464d69bbe69d8441fcedc6330790924cc3071490316fabd62d1ee1c2",
        "4dd65076edd1d82dd897231c9a8db3d2c093055823b2b29c76b85baffea91c74",
    ),
    15: (
        "observe_layer_fifteen_attention",
        "0aebc2c73e1cab541557a22db39f7a208eac5597ae639a29f987c16af9cfb03d",
        "c46e6f5119d9e68fe706c77d96692227fee6cc41e852c724ef2c26c855f2a064",
    ),
    19: (
        "observe_layer_nineteen_attention",
        "6ede2265e649935637e86a4542c8c72aa4d05a9593c2a7c3070fd643db6f512d",
        "edabe21f7ed4f77079b5ea6aded7de49aec56bd979ae3b867c78638dc1d794de",
    ),
    23: (
        "observe_layer_twenty_three_attention",
        "5bab2540201f8aec7cd25832fa3f69bbd7119cf3e4e6782dc35fa020ca2e4439",
        "32a3bf9bd379871750a4c8fcc2d936ff9a53cd3eb42a80187b111da5d586f515",
    ),
    27: (
        "observe_layer_twenty_seven_attention",
        "371a8db75b7dbcca259d1af604c9e523a4ffa9ba0527a988c7e90d4a2c851813",
        "5fe01e61c9d0e48ea1d571718a372c7a3552b18e269f51b0d0cab5d937c233a3",
    ),
    31: (
        "observe_layer_thirty_one_attention",
        "4fc81fcdea914ab355b149dd16d71ef6a6c090d4a8b6724a1648abbcc5f0b177",
        "35b80ec83a0091d3e2a147d270b9bc48db6c09db8281a3690405e4e5046bc2a2",
    ),
}


def stage(source, role, layer=7, *, paged_shadow=False):
    if paged_shadow and (layer < 15 or role != "mtp"):
        raise ValueError("Paged shadow requires the held-out verifier")
    function, control_pin, verifier_pin = OBSERVERS[layer]
    expected_pin = {"control": control_pin, "mtp": verifier_pin}[role]
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != expected_pin:
        raise ValueError("held-out successor attention source drifted")
    cache = CACHE_HOOK.replace("17 + n", "12 + n").replace("range(18, end + 1)", "range(13, end + 1)")
    cache = cache.replace("length=18", "length=13").replace(":18", ":13")
    if role == "control" or (layer >= 15 and not paged_shadow):
        start = cache.index("                            query =")
        end = cache.index('                            stages[site]["cache"]')
        cache = cache[:start] + cache[end:cache.index('                            stages[site]["paged"]')]
    anchor = '                        if site == "output":'
    hooks = replace(ATTENTION_HOOKS, anchor, cache + anchor)
    hooks = replace(hooks, '[17] if role == "control" else [17, 18, 19, 20]',
                    '[12] if role == "control" else [12, 13, 14, 15]')
    hooks = replace(hooks, "int(match[1]) == 3", f"int(match[1]) == {layer}")
    hooks = replace(hooks, 'f"attention17-rank{rank}.jsonl"', f'f"attention12-layer{layer}-rank{{rank}}.jsonl"')
    helper = f"\ndef {function}(runner, stack, packet, role, rank, folder):\n"
    helper += indent(dedent(hooks), "    ")
    registration = f'''            if step == 1:
                {function}(runner, stack, [pos for _, pos in targets],
                                            {role!r}, torch.distributed.get_rank(), Path("/ie026-capture"))
'''
    entry = "            for index,module in modules.items():\n"
    text = replace(raw.decode(), entry, registration + entry) + "\n" + helper
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=("control", "mtp"))
    parser.add_argument("--layer", type=int, choices=tuple(OBSERVERS), default=7)
    parser.add_argument("--paged-shadow", action="store_true")
    print(stage(**vars(parser.parse_args())), end="")

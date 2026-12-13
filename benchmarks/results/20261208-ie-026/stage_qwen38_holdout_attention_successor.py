"""Observe layer-seven attention without running paged replay in the serial arm."""
import argparse
from hashlib import sha256
from pathlib import Path
from textwrap import dedent, indent

from stage_qwen38_committed_attention import ATTENTION_HOOKS, CACHE_HOOK
from stage_qwen38_holdout_recurrent import replace


PINS = {
    "control": "bf4ada27969dee2e5c52b069b9e5a9744eb2e06b2c69506a8d8fc50e832519ca",
    "mtp": "52e45c5b586068e220c35b114df073032bf60e7bbcad10075a53e22dd290344f",
}


def stage(source, role):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != PINS[role]:
        raise ValueError("held-out successor attention source drifted")
    cache = CACHE_HOOK.replace("17 + n", "12 + n").replace("range(18, end + 1)", "range(13, end + 1)")
    cache = cache.replace("length=18", "length=13").replace(":18", ":13")
    if role == "control":
        start = cache.index("                            query =")
        end = cache.index('                            stages[site]["cache"]')
        cache = cache[:start] + cache[end:cache.index('                            stages[site]["paged"]')]
    anchor = '                        if site == "output":'
    hooks = replace(ATTENTION_HOOKS, anchor, cache + anchor)
    hooks = replace(hooks, '[17] if role == "control" else [17, 18, 19, 20]',
                    '[12] if role == "control" else [12, 13, 14, 15]')
    hooks = replace(hooks, "int(match[1]) == 3", "int(match[1]) == 7")
    hooks = replace(hooks, 'f"attention17-rank{rank}.jsonl"', 'f"attention12-layer7-rank{rank}.jsonl"')
    helper = "\ndef observe_successor_attention(runner, stack, packet, role, rank, folder):\n"
    helper += indent(dedent(hooks), "    ")
    registration = f'''            if step == 1:
                observe_successor_attention(runner, stack, [pos for _, pos in targets],
                                            {role!r}, torch.distributed.get_rank(), Path("/ie026-capture"))
'''
    entry = "            for index,module in modules.items():\n"
    text = replace(raw.decode(), entry, registration + entry) + "\n" + helper
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=tuple(PINS))
    print(stage(**vars(parser.parse_args())), end="")

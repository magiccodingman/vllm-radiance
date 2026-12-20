"""Reuse the committed attention and paged-cache observer on the held-out row."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_committed_attention import ATTENTION_HOOKS, CACHE_HOOK
from stage_qwen38_holdout_recurrent import replace


SOURCE = "181e921cdfcdeabed8d1b5aae9891d02a75b23da3422cca948a379295247e40f"


def stage(source, passive=False):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out decoder source drifted")
    # Take the same one-row logical cache prefix on both arms.
    cache_hook = CACHE_HOOK.replace("17 + n", "12 + n").replace("range(18, end + 1)", "range(13, end + 1)")
    cache_hook = cache_hook.replace("length=18", "length=13").replace(":18", ":13")
    site_anchor = '                        if site == "output":'
    hooks = ATTENTION_HOOKS if passive else replace(ATTENTION_HOOKS, site_anchor, cache_hook + site_anchor)
    hooks = replace(hooks, '[17] if role == "control" else [17, 18, 19, 20]',
                    '[12] if role == "control" else [12, 13, 14, 15]')
    hooks = replace(hooks, 'f"attention17-rank{rank}.jsonl"', 'f"attention12-rank{rank}.jsonl"')
    binding = '''
            if step == 1:
                packet = [pos for _, pos in targets]
                role = "control" if len(packet) == 1 else "mtp"
                rank = torch.distributed.get_rank()
                folder = Path("/ie026-capture")
'''
    # The historical hook is already nested inside a step-specific scope.
    hooks = "".join("    " + line if line.strip() else line for line in hooks.splitlines(keepends=True))
    anchor = "            for index,module in modules.items():\n"
    text = replace(raw.decode(), anchor, binding + hooks + anchor)
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--passive", action="store_true")
    print(stage(**vars(parser.parse_args())), end="")

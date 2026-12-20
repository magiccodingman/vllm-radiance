"""Reuse the bounded convolution capture on the held-out layer-one site only."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from textwrap import indent

from stage_qwen38_holdout_recurrent import replace

SOURCE = "37540c44a60e84b4b8a9bed411c4d6ee2fb6b92673cb4329f7ece1813f744a21"


def stage(source, private_patch):
    if sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("held-out family observer source drift")
    patch = replace(private_patch.read_text(), "/ie026-capture/gdn0-rank{rank}.jsonl",
                    "/ie026-capture/gdn{frame['layer']}-rank{rank}.jsonl")
    proc = subprocess.run(["patch", "--batch", "--forward", "-p1", "-o", "-", str(source)],
                          input=patch, capture_output=True, text=True, check=True)
    text = replace(proc.stdout, '    if site == "convolution_split":\n',
                   '    if frame["layer"] == 1 and site == "convolution_split":\n')
    text = replace(text, '    packed_weight = weight.detach().cpu().contiguous()\n'
                   '    packed_bias = None if bias is None else bias.detach().cpu().contiguous()\n',
                   '    if frame["layer"] == 1:\n'
                   '        packed_weight = weight.detach().cpu().contiguous()\n'
                   '        packed_bias = None if bias is None else bias.detach().cpu().contiguous()\n')
    start = text.index("        captures.append(dict(")
    stop = text.index('    frame["rows"]["convolution_operands"]', start)
    text = text[:start] + '        if frame["layer"] == 1:\n' + indent(text[start:stop], "    ") + text[stop:]
    text = replace(text, '    frame["private_convolution_inputs"] = captures\n',
                   '    if frame["layer"] == 1:\n        frame["private_convolution_inputs"] = captures\n')
    compile(text, str(source), "exec")
    source.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("private_patch", type=Path)
    stage(**vars(parser.parse_args()))

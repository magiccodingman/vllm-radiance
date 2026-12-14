"""Stage the layer 29 resident boundary tap without changing model arithmetic."""

import argparse
from hashlib import sha256
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = args.source.read_bytes()
if sha256(raw).hexdigest() != "36532fb53af74af8660ae75684f4e01a29cd3d443658f83e8901256e95dfdb53":
    raise ValueError("Unexpected resident decoder observer identity")
source = raw.decode()
for site, tensor in (
    ("attention_input", "block_input"), ("attention_result", "attn_out"),
    ("mlp_input", "block_input"),
):
    anchor = f'            observe_target_layer("layer28.{site}", {tensor})\n'
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected layer boundary anchor: {site}")
    source = source.replace(anchor, anchor + (
        '        if self.layer_idx == 29:\n'
        '            from vllm.v1.worker.gpu.radiance_grouped_observer import captures_layer29_boundary\n'
        '            if captures_layer29_boundary():\n'
        f'                observe_target_layer("layer29.{site}", {tensor})\n'
    ))
compile(source, str(args.output), "exec")
with args.output.open("x") as output:
    output.write(source)

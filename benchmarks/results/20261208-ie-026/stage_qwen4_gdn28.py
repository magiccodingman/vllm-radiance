"""Stage the passive layer 28 GDN trace from the pinned boundary run."""

import argparse
from hashlib import sha256
from pathlib import Path


def pinned_source(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source identity: {path.name}")
    return raw.decode()


def replace_anchor(source, anchor, replacement, count=1):
    if source.count(anchor) != count:
        raise ValueError(f"Unexpected observer anchor: {anchor!r}")
    return source.replace(anchor, replacement)


parser = argparse.ArgumentParser(description=__doc__)
for name in ("gdn_source", "gdn_output", "linear_source", "linear_output"):
    parser.add_argument(name, type=Path)
args = parser.parse_args()

gdn = pinned_source(args.gdn_source, "f519f627677528090ce0d9f7dcdd8892e88f5c7a5f4cb6df0a9802d91799b05f")
gdn = replace_anchor(
    gdn, "'.layers.26.linear_attn'))",
    "'.layers.26.linear_attn', '.layers.28.linear_attn'))", count=3,
)
prefix = '            if self.prefix.endswith(".layers.26.linear_attn"):\n                site_prefix = "gdn26."\n'
gdn = replace_anchor(gdn, prefix, prefix + prefix.replace("26", "28"), count=2)

linear = pinned_source(
    args.linear_source, "15f47ac232a7bd7218017dc05068973f572146c49a5b2cab4cd7d4ce11dff830",
)
flag = '        trace_gdn_twenty = self.prefix.endswith(".layers.26.linear_attn.out_proj")\n'
linear = replace_anchor(
    linear, flag, flag + '        trace_gdn_28 = self.prefix.endswith(".layers.28.linear_attn.out_proj")\n',
)
for stage, tensor in (("out_local", "output_parallel"), ("out_reduced", "output")):
    anchor = f'            observe_target_layer("gdn26.{stage}", {tensor})\n'
    capture = "        if trace_gdn_28:\n"
    if stage == "out_local":
        capture += "            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n"
    capture += f'            observe_target_layer("gdn28.{stage}", {tensor})\n'
    linear = replace_anchor(linear, anchor, anchor + capture)

for source, output in ((gdn, args.gdn_output), (linear, args.linear_output)):
    compile(source, str(output), "exec")
    with output.open("x") as stream:
        stream.write(source)

"""Add layer-29 fingerprints to the exact suspended A12 source pair."""

import argparse
from hashlib import sha256
from pathlib import Path


def stage(path, digest, edits):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected checkpoint source: {path.name}")
    source = raw.decode()
    for anchor, replacement, count in edits:
        if source.count(anchor) != count:
            raise ValueError(f"unexpected layer-29 anchor: {anchor!r}")
        source = source.replace(anchor, replacement)
    compile(source, str(path), "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pinned", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    suffix = "'.layers.28.linear_attn'))"
    prefix = '            if self.prefix.endswith(".layers.28.linear_attn"):\n                site_prefix = "gdn28."\n'
    flag = '        trace_gdn_28 = self.prefix.endswith(".layers.28.linear_attn.out_proj")\n'
    gdn = stage(args.pinned / "qwen_gdn_linear_attn.py",
                "8612e2ced00313083e5a8b6c9dc9893f6201ecbadc73641b9f3789e96ad38d95", (
                    (suffix, "'.layers.28.linear_attn', '.layers.29.linear_attn'))", 3),
                    (prefix, prefix + prefix.replace("28", "29"), 2),
                ))
    edits = [(flag, flag + flag.replace("28", "29"), 1)]
    for branch in (
        '        if trace_gdn_28:\n'
        '            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n'
        '            observe_target_layer("gdn28.out_local", output_parallel)\n',
        '        if trace_gdn_28:\n'
        '            observe_target_layer("gdn28.out_reduced", output)\n',
    ):
        edits.append((branch, branch + branch.replace("28", "29"), 1))
    linear = stage(args.pinned / "linear.py",
                   "82a9304f2bb2c3558d2644b0fef8d71590dc798c779a3a120dbf1bb01af7a8c3", edits)
    for name, source in (("qwen_gdn_linear_attn.py", gdn), ("linear.py", linear)):
        with (args.output / name).open("x") as output:
            output.write(source)


if __name__ == "__main__":
    main()

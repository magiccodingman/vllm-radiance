"""Add GDN fingerprints to a pinned A12 source pair."""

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
            raise ValueError(f"unexpected GDN anchor: {anchor!r}")
        source = source.replace(anchor, replacement)
    compile(source, str(path), "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pinned", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, choices=(1, 29, 33), default=29)
    args = parser.parse_args()
    layer = args.layer
    prior, gdn_digest, linear_digest = {
        1: (33, "a3f9febe46418c8ef9944d4c18fb3292f7f151390b4ae441627ff6e49b307a13",
            "72321a42b954eb7de448dee0b5293e34123facf38bbfdafd5a222a3171889d5f"),
        29: (28, "8612e2ced00313083e5a8b6c9dc9893f6201ecbadc73641b9f3789e96ad38d95",
             "82a9304f2bb2c3558d2644b0fef8d71590dc798c779a3a120dbf1bb01af7a8c3"),
        33: (30, "310f8d75f5620b5e5f2d3ee70ebdeea9bacc1d418e1300d227f067ef50dd9b7c",
             "68f79f262405d41bd127e9cee77f1db2f1f6835f184cce63fb92535018278d10"),
    }[layer]
    suffix = f"'.layers.{prior}.linear_attn'))"
    prefix = (f'            if self.prefix.endswith(".layers.{prior}.linear_attn"):\n'
              f'                site_prefix = "gdn{prior}."\n')
    flag = f'        trace_gdn_{prior} = self.prefix.endswith(".layers.{prior}.linear_attn.out_proj")\n'
    gdn = stage(args.pinned / "qwen_gdn_linear_attn.py", gdn_digest, (
        (suffix, f"'.layers.{prior}.linear_attn', '.layers.{layer}.linear_attn'))", 3),
        (prefix, prefix + prefix.replace(str(prior), str(layer)), 2),
    ))
    edits = [(flag, flag + flag.replace(str(prior), str(layer)), 1)]
    for branch in (
        f'        if trace_gdn_{prior}:\n'
        '            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n'
        f'            observe_target_layer("gdn{prior}.out_local", output_parallel)\n',
        f'        if trace_gdn_{prior}:\n'
        f'            observe_target_layer("gdn{prior}.out_reduced", output)\n',
    ):
        edits.append((branch, branch + branch.replace(str(prior), str(layer)), 1))
    linear = stage(args.pinned / "linear.py", linear_digest, edits)
    for name, source in (("qwen_gdn_linear_attn.py", gdn), ("linear.py", linear)):
        with (args.output / name).open("x") as output:
            output.write(source)


if __name__ == "__main__":
    main()

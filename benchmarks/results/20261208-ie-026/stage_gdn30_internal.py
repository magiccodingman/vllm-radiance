"""Extend the pinned GDN observer stages to layer 30 without a replay."""

import argparse
from pathlib import Path

from stage_qwen4_gdn29 import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    suffix = "'.layers.29.linear_attn'))"
    prefix = (
        '            if self.prefix.endswith(".layers.29.linear_attn"):\n'
        '                site_prefix = "gdn29."\n'
    )
    gdn = stage(args.source / "qwen_gdn_linear_attn.py",
                "64fd91cd58bb7b8fa26dd40b6e595d7cd2c7a97ffc939fce91f83be99fcac306", (
                    (suffix, "'.layers.29.linear_attn', '.layers.30.linear_attn'))", 3),
                    (prefix, prefix + prefix.replace("29", "30"), 2),
                ))
    flag = '        trace_gdn_29 = self.prefix.endswith(".layers.29.linear_attn.out_proj")\n'
    edits = [(flag, flag + flag.replace("29", "30"), 1)]
    for branch in (
        '        if trace_gdn_29:\n'
        '            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n'
        '            observe_target_layer("gdn29.out_local", output_parallel)\n',
        '        if trace_gdn_29:\n'
        '            observe_target_layer("gdn29.out_reduced", output)\n',
    ):
        edits.append((branch, branch + branch.replace("29", "30"), 1))
    linear = stage(args.source / "linear.py",
                   "43f407d1607b7cc45b20b873b6de21fab2d6d47d3079df62764704ae3fdaa7c8", edits)
    for name, source in (("qwen_gdn_linear_attn.py", gdn), ("linear.py", linear)):
        with (args.output / name).open("x") as stream:
            stream.write(source)


if __name__ == "__main__":
    main()

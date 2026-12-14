"""Attach the bounded raw-operand hook to a pinned passive GDN source."""

import argparse
from pathlib import Path

from stage_qwen4_gdn29 import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, choices=(29, 30), default=29)
    args = parser.parse_args()
    anchor = "            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family\n"
    observer = '''            if self.prefix.endswith(".layers.29.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn29_operands

                capture_gdn29_operands(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                )
'''
    digest = "4ee020e1cba8c5a237b8a2c40bdfec5c485c4955011cacef348fc6f67aa700be"
    if args.layer == 30:
        digest = "310f8d75f5620b5e5f2d3ee70ebdeea9bacc1d418e1300d227f067ef50dd9b7c"
        observer = observer.replace(".layers.29.", ".layers.30.").replace(
            "capture_gdn29_operands", "capture_gdn_operands"
        ).replace("                    hidden_states,", "                    30, hidden_states,")
    source = stage(args.source, digest, (
        (anchor, observer + anchor, 1),
    ))
    with args.output.open("x") as stream:
        stream.write(source)


if __name__ == "__main__":
    main()

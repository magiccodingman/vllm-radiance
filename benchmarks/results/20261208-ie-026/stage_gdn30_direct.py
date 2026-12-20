"""Stage the focal-only direct BF16 diagnostic in the pinned narrow GDN path."""

import argparse
from pathlib import Path

from stage_qwen4_gdn29 import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    anchor = '            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family\n'
    hook = '''            if self.prefix.endswith(".layers.30.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn30_direct_linear

                projected_states_qkvz = apply_gdn30_direct_linear(
                    hidden_states, self.in_proj_qkvz.weight, self.in_proj_qkvz.bias,
                    projected_states_qkvz,
                )
'''
    source = stage(args.source, "310f8d75f5620b5e5f2d3ee70ebdeea9bacc1d418e1300d227f067ef50dd9b7c",
                   ((anchor, hook + anchor, 1),))
    with args.output.open("x") as stream:
        stream.write(source)


if __name__ == "__main__":
    main()

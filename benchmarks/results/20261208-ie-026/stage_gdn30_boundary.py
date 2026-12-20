"""Add passive layer-30 decoder boundaries to the pinned A12 model."""

import argparse
from pathlib import Path
from stage_qwen4_gdn29 import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edits = []
    for site, tensor in (
        ("attention_input", "block_input"),
        ("attention_result", "attn_out"),
        ("mlp_input", "block_input"),
    ):
        anchor = f'                observe_target_layer("layer29.{site}", {tensor})\n'
        tap = (
            '        if self.layer_idx == 30:\n'
            '            from vllm.v1.worker.gpu.radiance_grouped_observer import captures_layer30_boundary\n'
            '            if captures_layer30_boundary():\n'
            f'                observe_target_layer("layer30.{site}", {tensor})\n'
        )
        edits.append((anchor, anchor + tap, 1))
    output = stage(args.source,
                   "4c516a3fe2e2a920785d73884dd4dbf8748dc3e9e0e0023fd51d367d1a316116", edits)
    with args.output.open("x") as stream:
        stream.write(output)


if __name__ == "__main__":
    main()

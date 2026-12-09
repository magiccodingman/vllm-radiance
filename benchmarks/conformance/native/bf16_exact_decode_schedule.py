"""Measure one-launch exact BF16 reduction schedules at small M."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import Pipeline, load_checkpoint_weights, same_bits
from bf16_digit_center import gpu_dot
from bf16_fused_exact_prefill import controls, fused_exact
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def boundary_controls():
    spans = (0, 36, 37, 63, 64)
    x = torch.zeros((len(spans), 2048), dtype=torch.bfloat16)
    w = torch.ones((1, 2048), dtype=torch.bfloat16)
    for row, span in enumerate(spans):
        x[row, :3] = torch.tensor([2**span, 1, -(2**span)], dtype=x.dtype)
    ref = [exact_dot_bf16(row, words(w)[0]) if span <= 63 else 0x7FC0
           for row, span in zip(words(x), spans, strict=True)]
    xd, wd = x.cuda().view(torch.int16), w.cuda().view(torch.int16)
    output = torch.empty((len(spans), 1), dtype=torch.int16, device=xd.device)
    for narrow in (False, True):
        fused_exact[(len(spans),)](xd, wd, output, len(spans), 1, 2048, narrow, num_warps=4)
        if output.flatten().tolist() != ref:
            raise RuntimeError(f"span boundary mismatch, narrow={narrow}")
    return dict(spans=spans, output_words=ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--narrow-first", action="store_true")
    parser.add_argument("--boundaries-only", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    if args.boundaries_only:
        print(json.dumps(boundary_controls()))
        return
    cpu_w = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    w = cpu_w.cuda()
    n, k = w.shape
    if k != 2048:
        raise SystemExit("expected K2048")
    focal_cols = [0, 1, n // 2, n - 1]
    ref_w = words(cpu_w[focal_cols])
    generator = torch.Generator().manual_seed(8171)
    print(json.dumps(dict(family=args.family, holdout=args.holdout,
                          weight_sha256=fingerprint(cpu_w), narrow_first=args.narrow_first,
                          negative_controls=controls(args.narrow_first))), flush=True)

    for m in (1, 2, 4, 8, 16):
        cpu_x = torch.randn((m, k), generator=generator, dtype=torch.bfloat16)
        x = cpu_x.cuda()
        y = torch.empty((m, n), dtype=x.dtype, device=x.device)
        stock = torch.empty_like(y)
        pipeline = Pipeline(x, w, fallback_capacity=m * n // 8)
        pipeline.run()
        reference = pipeline.output.clone()
        if not torch.isfinite(reference).all():
            raise RuntimeError("staged reference rejected")
        expected = [[exact_dot_bf16(row, col) for col in ref_w] for row in words(cpu_x)]

        def stock_op():
            torch.mm(x, w.T, out=stock)

        def staged_op():
            pipeline.packing()
            gpu_dot(pipeline.digits, pipeline.weight_digits, pipeline.center, (32, 64), block_k=128)
            pipeline.certification()
            pipeline.fallback()

        cases = [(2, False), (2, True), (4, True), (2, False)] if args.narrow_first else [
            (warps, False) for warps in (4, 1, 2, 8, 4)
        ]
        for warps, narrow in cases:
            def operation():
                fused_exact[(m * n,)](x.view(torch.int16), w.view(torch.int16),
                                      y.view(torch.int16), m, n, k, narrow, num_warps=warps)

            operation()
            if not same_bits(y, reference) or words(y[:, focal_cols]) != expected:
                raise RuntimeError(f"exact output mismatch at M{m}, {warps} waves")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                operation()
            x[0].neg_()
            graph.replay()
            if same_bits(y[0], reference[0]):
                raise RuntimeError("changed graph input did not affect the output")
            x[0].neg_()
            graph.replay()
            if not same_bits(y, reference):
                raise RuntimeError("restored graph result mismatch")
            print(json.dumps(dict(m=m, n=n, warps=warps, narrow=narrow, compared_words=m*n,
                                  oracle_checks=m*len(focal_cols),
                                  exact_ms=ms(operation), graph_ms=ms(graph.replay),
                                  staged_k128_ms=ms(staged_op), stock_ms=ms(stock_op))), flush=True)


if __name__ == "__main__":
    main()

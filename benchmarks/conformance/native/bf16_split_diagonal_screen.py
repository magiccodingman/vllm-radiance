"""Measure exact BF16 centers with separate radix diagonal accumulators."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton

from bf16_certified_digit_pipeline import Pipeline, eval_certificate, load_checkpoint_weights, same_bits
from bf16_digit_center import gpu_dot
from bf16_fused_exact_prefill import run_fused
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint


def panel(weights, rows, waves_screen=False):
    n, k = weights.shape
    x = torch.randn((rows, k), generator=torch.Generator().manual_seed(5120), dtype=torch.bfloat16).cuda()
    p = Pipeline(x, weights, fallback_capacity=rows*n // 8)
    other = torch.empty_like(p.center)
    expected = torch.empty_like(p.output)
    run_fused(x, weights, expected)
    p.packing()
    p.product(block_k=128)
    center = p.center.clone()

    if waves_screen:
        measured = []
        def wave_op(waves):
            p.packing()
            compiled = gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128,
                               waves_per_eu=waves)
            p.certification()
            p.fallback(narrow_first=True)
            return compiled


        for waves in (0, 2, 4, 8, 0):
            compiled = wave_op(waves)
            if not same_bits(expected, p.output) or not torch.equal(center, p.center):
                raise RuntimeError(f"waves-per-EU {waves} changed an exact result")
            measured.append(dict(waves_per_eu=waves, registers=compiled.n_regs,
                                 spills=getattr(compiled, "n_spills", None),
                                 full_ms=[ms(lambda: wave_op(waves)) for _ in range(3)]))
        paired = [{str(waves): ms(lambda: wave_op(waves)) for waves in order}
                  for order in ((0, 2, 4), (4, 2, 0), (2, 0, 4), (4, 0, 2))]
        return dict(m=rows, n=n, k=k, compared_words=rows*n, waves_screen=measured, paired=paired)

    def product(split):
        if split is None:
            return [p.product(block_k=128)]
        return [
            gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128,
                    diagonals=(0, split)),
            gpu_dot(p.digits, p.weight_digits, other, (32, 64), block_k=128,
                    diagonals=(split + 1, 4)),
        ]

    def run(split):
        p.packing()
        compiled = product(split)
        p.count.zero_()
        eval_certificate[(triton.cdiv(rows*n, 128),)](
            p.center, p.meta, p.weight_meta, p.output.view(torch.int16), p.indices,
            p.count, n, rows*n, p.capacity, 128, 0,
            other_center=other if split is not None else None, num_warps=4,
        )
        p.fallback(narrow_first=True)
        return compiled

    data = []
    for split in (None, 1, 2, None):
        kernels = run(split)
        if not same_bits(expected, p.output) or not torch.isfinite(p.output).all():
            raise RuntimeError(f"split {split} changed an exact BF16 word")
        reconstructed = p.center if split is None else p.center + other
        if not torch.equal(center, reconstructed):
            raise RuntimeError(f"split {split} did not reconstruct the integer center")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(split)
        x[0].neg_()
        graph.replay()
        if same_bits(expected[0], p.output[0]):
            raise RuntimeError("split graph did not observe input change")
        x[0].neg_()
        graph.replay()
        if not same_bits(expected, p.output):
            raise RuntimeError("split graph failed full restoration")
        data.append(dict(split_after=split, queued=int(p.count), exact_words=rows*n,
                         registers=[kernel.n_regs for kernel in kernels],
                         center_ms=ms(lambda: product(split)), full_ms=[ms(lambda: run(split)) for _ in range(3)],
                         graph_ms=ms(graph.replay)))
    names = {"control": None, "lower_two": 1, "lower_three": 2}
    paired = []
    for order in (("control", "lower_two", "lower_three"), ("lower_three", "lower_two", "control"),
                  ("lower_two", "control", "lower_three"), ("lower_three", "control", "lower_two")):
        paired.append({name: ms(lambda: run(names[name])) for name in order})
    return dict(m=rows, n=n, k=k, added_bytes=other.numel()*other.element_size(), arms=data, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--waves-screen", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    print(json.dumps(dict(family=args.family, holdout=args.holdout, weight_sha256=fingerprint(weights))), flush=True)
    w = weights.cuda()
    for m in ((1424,) if args.waves_screen else (8, 1424)):
        print(json.dumps(panel(w, m, waves_screen=args.waves_screen)), flush=True)


if __name__ == "__main__":
    main()

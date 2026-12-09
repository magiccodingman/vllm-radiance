"""Count conditional BF16 fallback cells without installing a runtime path."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from invariant_bf16_screen import project, words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.bf16_rounding_screen import fp32_radius, inside_rounding_cell


def measure(x, weights):
    m, k = x.shape
    n = len(weights)
    device_x, device_w = x.cuda(), weights.cuda()
    fp32 = torch.empty((m, n), dtype=torch.float32, device="cuda")
    # Uncompensated tree so the relative error model is explicit.
    project[(triton.cdiv(m, 64), n // 64)](
        device_x, device_w, fp32, m, n, k, 64, 64, 0, 64,
        num_warps=4, enable_fp_fusion=False,
    )
    abs_dot = torch.mm(x.double().abs(), weights.double().abs().T).tolist()
    rounded = words(fp32.bfloat16())
    centers = fp32.cpu().tolist()
    norm_bound = torch.outer(x.double().norm(dim=1), weights.double().norm(dim=1)).tolist()
    return abs_dot, norm_bound, rounded, centers


def accumulator_range(x_words, w_words):
    """Conservative common-scale bit budget for unrounded integer products."""
    def bounds(words_):
        exponents = [max(1, (word >> 7) & 255) for word in words_ if word & 0x7FFF]
        return (min(exponents), max(exponents)) if exponents else (0, 0)

    w_bounds = [bounds(row) for row in w_words]
    k = len(x_words[0])
    base_bits = 16 + (k - 1).bit_length()
    histogram = {}
    for row in x_words:
        a_lo, a_hi = bounds(row)
        for b_lo, b_hi in w_bounds:
            bits = base_bits + (a_hi - a_lo) + (b_hi - b_lo)
            histogram[bits] = histogram.get(bits, 0) + 1
    return histogram


def summarize(x, w):
    absolute, norm_bound, rounded, centers = measure(x, w)
    x_words, w_words = words(x), words(w)
    k = x.shape[1]
    exact = [[exact_dot_bf16(row, col) for col in w_words] for row in x_words]
    output = []
    cases = (
        (2 * k, "conservative_abs_dot", absolute),
        (2 * k, "conservative_cauchy", norm_bound),
        (64 + k // 64, "hypothetical_tile_depth", absolute),
        (64 + k // 64, "hypothetical_tile_depth_cauchy", norm_bound),
    )
    for depth, label, bound in cases:
        per_row = []
        for sums, candidate, interim, truth in zip(bound, rounded, centers, exact, strict=True):
            flags = [
                not inside_rounding_cell(center, fp32_radius(total, k, depth), word)
                for center, total, word in zip(interim, sums, candidate, strict=True)
            ]
            errors = [got != want for got, want in zip(candidate, truth, strict=True)]
            per_row.append({
                "cells": len(candidate), "ambiguous": sum(flags),
                "initial_disagreements": sum(errors),
                "unflagged_disagreements": sum(error and not flag for error, flag in zip(errors, flags, strict=True)),
            })
        output.append({"model": label, "depth": depth, "rows": per_row})
    return {"rounding_screens": output, "integer_bit_budget_histogram": accumulator_range(x_words, w_words)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = (
        "3.mlp_hyper_connection.input_mix_weight_down.weight",
        "4.attn_hyper_connection.input_mix_weight_down.weight",
        "0.linear_attn.out_proj.weight",
        "3.self_attn.q_proj.weight",
        "3.mlp.shared_expert.gate_proj.weight",
    )
    result = {}
    for suffix in names:
        key = "model.language_model.layers." + suffix
        with safe_open(root / index[key], framework="pt", device="cpu") as shard:
            w = shard.get_slice(key)[:256, :].contiguous()
        if w.dtype != torch.bfloat16 or w.shape[1] not in (2048, 4096, 8192):
            raise ValueError("unsupported checkpoint projection")
        x = torch.randn((8, w.shape[1]), generator=torch.Generator().manual_seed(25)).bfloat16()
        x[1] = x[1].abs()
        x[2, 1::2] *= 2**-7
        x[3, :w.shape[1] // 2] = 0
        result[suffix] = summarize(x, w)

    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    w = torch.ones((64, 128), dtype=torch.bfloat16)
    x[0, [0, 1, 2]] = torch.tensor([2**30, 1, -(2**30)], dtype=torch.bfloat16)
    x[1, [0, 63, 64]] = x[0, :3]
    result["cancellation"] = summarize(x, w)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

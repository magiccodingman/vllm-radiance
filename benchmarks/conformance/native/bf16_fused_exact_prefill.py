"""Screen one-launch exact BF16 GEMM with descriptor-bounded integer arithmetic."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_integer_decode import align_signed_word, merge, round_words, sum_aligned_words
from bf16_integer_tiles import allocations, launch, ms
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@triton.jit
def exact_cell(x, w, cell, n: tl.constexpr, k: tl.constexpr,
               narrow_first: tl.constexpr = False, extended: tl.constexpr = False):
    inner = tl.arange(0, k)
    lhs = tl.load(x + (cell // n) * k + inner).to(tl.int32)
    rhs = tl.load(w + (cell % n) * k + inner).to(tl.int32)
    le = (lhs >> 7) & 255
    re = (rhs >> 7) & 255
    lm = (lhs & 127) + tl.where(le != 0, 128, 0)
    rm = (rhs & 127) + tl.where(re != 0, 128, 0)
    magnitude = lm * rm
    valid = tl.max(((le == 255) | (re == 255)).to(tl.int32), axis=0) == 0
    powers = tl.maximum(le, 1) + tl.maximum(re, 1) - 268
    base = tl.min(tl.where(magnitude != 0, powers, 256), axis=0)
    top = tl.max(tl.where(magnitude != 0, powers, -512), axis=0)
    relative = tl.maximum(powers - base, 0)
    product = tl.where((lhs ^ rhs) < 0, -magnitude, magnitude).to(tl.int64)
    span = top - base
    if extended:
        tl.static_assert(k <= 2048, "extended accumulation requires K <= 2048")
        if span <= 63:
            rounded = round_bounded_product(product, relative, base, span, k, narrow_first)
        elif span <= 100:
            # 16 bits for a nonzero product, at most 100 of alignment,
            # and 11 for reduction. The signed result fits 128 bits.
            hi, lo = align_signed_word(product, tl.minimum(relative, 100))
            rounded = sum_aligned_words(hi, lo, base, 0)
        else:
            rounded = 0x7FC0
    else:
        rounded = round_bounded_product(product, relative, base, span, k, narrow_first)
    return tl.where(valid, rounded, 0x7FC0)


@triton.jit
def round_bounded_product(product, relative, base, span, k: tl.constexpr, narrow_first: tl.constexpr):
    shift = tl.minimum(relative, 63)
    if narrow_first:
        tl.static_assert(k <= 2048, "narrow accumulation requires K <= 2048")
        # 16 significand bits + at most 36 shift bits + 11 summation bits.
        if span <= 36:
            value = tl.sum(product << shift, axis=0)
            rounded = round_words((value >> 63).to(tl.uint64), value.to(tl.uint64), base)
        else:
            rounded = round_wide_product(product, shift, base)
    else:
        rounded = round_wide_product(product, shift, base)
    return tl.where(span <= 63, rounded, 0x7FC0)


@triton.jit
def round_wide_product(product, shift, base):
    mask = tl.full((), 0xFFFFFFFF, tl.uint64)
    low = tl.sum((product.to(tl.uint64) << shift) & mask, axis=0)
    high = tl.sum(tl.where(shift <= 32, product >> ((32 - shift) & 63),
                           product << ((shift - 32) & 63)), axis=0)
    # K <= 8192, so the unsigned lower and signed upper sums cannot overflow.
    upper = (high + (low >> 32).to(tl.int64)).to(tl.uint64)
    lo_word = (upper << 32) | (low & mask)
    hi_word = ((upper.to(tl.int64)) >> 32).to(tl.uint64)
    return round_words(hi_word, lo_word, base)


@triton.jit
def fused_exact(x, w, y, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
                narrow_first: tl.constexpr = False):
    cell = tl.program_id(0)
    tl.store(y + cell, exact_cell(x, w, cell, n, k, narrow_first))


def run_fused(x, w, y, *, narrow_first=False):
    m, k = x.shape
    n = len(w)
    if narrow_first and k > 2048:
        raise ValueError("narrow accumulation requires K <= 2048")
    fused_exact[(m * n,)](x.view(torch.int16), w.view(torch.int16), y.view(torch.int16),
                          m, n, k, narrow_first, num_warps=4)


def controls(narrow_first=False):
    x = torch.zeros((4, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((1, 128), device="cuda", dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([2**60, 1, -(2**60)], device="cuda", dtype=torch.bfloat16)
    x[1] = -x[0]
    x[2, :3] = torch.tensor([2**80, 1, -(2**80)], device="cuda", dtype=torch.bfloat16)
    x[3, 0] = float("nan")
    y = torch.empty((len(x), 1), device="cuda", dtype=x.dtype)
    run_fused(x, w, y, narrow_first=narrow_first)
    observed = [word[0] for word in words(y)]
    if observed != [0x3F80, 0xBF80, 0x7FC0, 0x7FC0]:
        raise AssertionError(f"failed fused controls: {observed}")
    return observed


def panel(cpu_weight, rows):
    w = cpu_weight.cuda()
    n, k = w.shape
    rng = torch.Generator().manual_seed(201282)
    focal = torch.randn(k, generator=rng).bfloat16()
    shifted = focal.clone()
    shifted[1::2] *= 2**-9
    inputs = (focal, shifted)
    weight_words = words(cpu_weight)
    references = []
    for row in inputs:
        row_words = words(row)
        references.append([exact_dot_bf16(row_words, column) for column in weight_words])
    records = []
    for m in rows:
        x = torch.randn((m, k), generator=rng).bfloat16().cuda()
        y = torch.empty((m, n), device=x.device, dtype=x.dtype)
        old = torch.empty_like(y)
        stock = torch.empty_like(y)
        partial, powers = allocations(m, n, k, 128, wide=True)

        def fused():
            run_fused(x, w, y)

        def tiled():
            launch(x, w, partial, powers, 128, wide=True)
            merge(partial, powers, old, wide=True)

        fused()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused()
        checks = []
        for pos in sorted({0, m // 2, m - 1}):
            for row, truth in zip(inputs, references, strict=True):
                x[pos].copy_(row)
                graph.replay()
                graph_words = words(y[pos])
                fused()
                eager = words(y[pos])
                tiled()
                checks.append({
                    "position": pos,
                    "wrong_admitted": sum(a != b and a != 0x7FC0 for a, b in zip(eager, truth, strict=True)),
                    "range_rejections": eager.count(0x7FC0),
                    "graph_differences": sum(a != b for a, b in zip(eager, graph_words, strict=True)),
                    "tiled_differences": sum(a != b for a, b in zip(eager, words(old[pos]), strict=True)),
                })
        records.append({
            "m": m, "n": n, "k": k, "checks": checks, "all_rejected": int((y.view(torch.int16) == 0x7FC0).sum()),
            "fused_ms": ms(fused), "tiled_ms": ms(tiled),
            "stock_ms": ms(lambda: torch.mm(x, w.T, out=stock)),
            "explicit_accumulator_workspace_bytes": 0,
            "tiled_workspace_bytes": partial.numel() * 10,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit physical GPU mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected one gfx1201 device")
    root = args.checkpoint_root
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    descriptors = {
        "4.attn_hyper_connection.input_mix_weight_down.weight": (0, 256, (1, 32, 128, 512, 1418)),
        "0.linear_attn.out_proj.weight": (0, 256, (1, 128, 512)),
        "3.self_attn.indexer.index_qk_proj.weight": (512, 640, (1, 128, 512)),
        "3.mlp.shared_expert.gate_proj.weight": (0, 256, (1, 128, 512)),
    }
    result = {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "controls": controls(), "panels": {}}
    for suffix, (lo, hi, rows) in descriptors.items():
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weight = shard.get_slice(name)[lo:hi].contiguous()
        if weight.dtype != torch.bfloat16 or weight.shape[1] not in (2048, 4096, 8192):
            raise ValueError("unsupported checkpoint matrix")
        result["panels"][name] = {
            "weight_sha256": hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "weight_row_range": [lo, hi], "records": panel(weight, rows),
        }
    print(json.dumps(result, indent=2))
    if any(c["wrong_admitted"] or c["graph_differences"]
           for p in result["panels"].values() for r in p["records"] for c in r["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

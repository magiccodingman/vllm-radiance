"""Bounded exact BF16 decode GEMM with a device-resident integer merge."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_integer_tiles import allocations, launch, merge_row, ms
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16, round_scaled_bf16


@triton.jit
def high_bit(word):
    result = tl.full(word.shape, 0, tl.int32)
    for width in tl.static_range(5, -1, -1):
        shift = 1 << width
        upper = word >> shift
        result += tl.where(upper != 0, shift, 0)
        word = tl.where(upper != 0, upper, word)
    return result


@triton.jit
def right_shift_128(hi, lo, shift):
    lower = lo >> (shift & 63)
    carry = tl.where((shift & 63) != 0, hi << ((-shift) & 63), 0)
    return tl.where(shift >= 128, 0, tl.where(shift >= 64, hi >> (shift & 63), lower | carry))


@triton.jit
def round_words(hi, lo, base):
    negative = (hi >> 63) != 0
    old_lo = lo
    lo = tl.where(negative, -lo, lo)
    hi = tl.where(negative, ~hi + (old_lo == 0).to(tl.uint64), hi)
    zero = (hi | lo) == 0
    bit = tl.where(hi != 0, 64 + high_bit(hi), high_bit(lo))
    top_exponent = base + bit
    subnormal = top_exponent < -126
    shift = tl.where(subnormal, -133 - base, bit - 7)
    quotient = tl.where(shift < 0, lo << ((-shift) & 63), right_shift_128(hi, lo, shift))
    guard_shift = shift - 1
    guard = (shift > 0) & ((right_shift_128(hi, lo, guard_shift) & 1) != 0)
    low_mask = (tl.full((), 1, tl.uint64) << (guard_shift & 63)) - 1
    sticky = tl.where(
        guard_shift >= 128, ~zero,
        tl.where(guard_shift >= 64, (lo != 0) | ((hi & low_mask) != 0), (lo & low_mask) != 0),
    )
    rounded = (quotient + (guard & (sticky | ((quotient & 1) != 0))).to(tl.uint64)).to(tl.int32)
    carry = rounded == 256
    exp = top_exponent + carry.to(tl.int32)
    normal_word = tl.where(exp >= 128, 0x7F80, ((exp + 127) << 7) + tl.where(carry, 0, rounded - 128))
    magnitude = tl.where(subnormal, rounded, normal_word)
    return tl.where(zero, 0, magnitude | tl.where(negative, 0x8000, 0))


@triton.jit
def align_signed_word(value, shifts):
    bits = value.to(tl.uint64)
    lo = tl.where(shifts >= 64, 0, bits << (shifts & 63))
    hi = tl.where(shifts >= 64, bits << (shifts & 63),
                  tl.where(shifts == 0, (value >> 63).to(tl.uint64),
                           (value >> ((-shifts) & 63)).to(tl.uint64)))
    return hi, lo


@triton.jit
def sum_aligned_words(hi, lo, base, axis: tl.constexpr):
    # Sum 32-bit limbs in 64-bit lanes, then propagate carries modulo 2**128.
    mask = tl.full((), 0xFFFFFFFF, tl.uint64)
    limb0 = tl.sum(lo & mask, axis=axis)
    limb1 = tl.sum(lo >> 32, axis=axis) + (limb0 >> 32)
    limb2 = tl.sum(hi & mask, axis=axis) + (limb1 >> 32)
    limb3 = tl.sum(hi >> 32, axis=axis) + (limb2 >> 32)
    return round_words((limb3 << 32) | (limb2 & mask), (limb1 << 32) | (limb0 & mask), base)


@triton.jit
def merge_tiles(partial, exponents, output, tiles: tl.constexpr, cells: tl.constexpr,
                max_shift: tl.constexpr, pairs: tl.constexpr, wide: tl.constexpr):
    cell = tl.program_id(0) * pairs + tl.arange(0, pairs)
    pos = cell[:, None] * tiles + tl.arange(0, tiles)[None, :]
    subtotal = tl.load(partial + pos, cell[:, None] < cells, 0).to(tl.int64)
    power = tl.load(exponents + pos, cell[:, None] < cells, 0).to(tl.int32)
    base = tl.min(tl.where(subtotal != 0, power, 256), axis=1)
    top = tl.max(tl.where(subtotal != 0, power, -512), axis=1)
    rejected_tile = tl.max((power == 32767).to(tl.int32), axis=1) != 0
    relative = power - base[:, None]
    bits = subtotal.to(tl.uint64)
    if wide:
        magnitude = tl.where(subtotal < 0, -bits, bits)
        significant = tl.where(subtotal != 0, high_bit(magnitude) + 1 + relative, 0)
        # Each term has fewer than 2**significant magnitude units.
        budget = tl.max(significant, axis=1) + tl.constexpr(tiles.bit_length() - 1)
        rejected = rejected_tile | (budget > 127)
        shifts = tl.minimum(tl.maximum(relative, 0), 127)
        hi, lo = align_signed_word(subtotal, shifts)
    else:
        rejected = rejected_tile | (top - base > max_shift)
        shifts = tl.maximum(tl.minimum(relative, max_shift), 0)
        lo = bits << shifts
        hi = tl.where(shifts == 0, (subtotal >> 63).to(tl.uint64),
                      (subtotal >> ((-shifts) & 63)).to(tl.uint64))
    word = sum_aligned_words(hi, lo, base, 1)
    tl.store(output + cell, tl.where(rejected, 0x7FC0, word), cell < cells)


def merge(partial, exponents, output, *, wide=False):
    tiles = partial.shape[-1]
    if not 1 <= tiles <= (256 if wide else 128) or tiles & (tiles - 1):
        raise ValueError("unsupported merge geometry")
    max_shift = min(63, 127 - 63 - (tiles - 1).bit_length())
    cells = output.numel()
    merge_tiles[(triton.cdiv(cells, 4),)](
        partial, exponents, output.view(torch.int16), tiles, cells, max_shift, 4, wide, num_warps=4,
    )


def controls():
    # Force carries between limbs, cancellation across limbs, BF16 tie cases
    # and every declared rejection without depending on the partial kernel.
    rows = [
        ([1 << 61, 1, -(1 << 61), 0], [-20, 0, -20, -20]),
        ([-(1 << 60), 1, 1 << 60, 0], [30, 0, 30, 0]),
        ([-(1 << 60), -1, 1 << 60, 0], [30, 0, 30, 0]),
        ([1, 0, 0, 0], [-133, 0, 0, 0]),
        ([-1, 0, 0, 0], [-134, 0, 0, 0]),
        ([3, 0, 0, 0], [-134, 0, 0, 0]),
        ([1, 0, 0, 0], [-266, 0, 0, 0]),
        ([257, 0, 0, 0], [-8, 0, 0, 0]),
        ([259, 0, 0, 0], [-8, 0, 0, 0]),
        ([1, 0, 0, 0], [128, 0, 0, 0]),
        ([(1 << 60) + (1 << 52) + 1, 0, 0, 0], [-60, 0, 0, 0]),
        ([1 << 60, 1 << 52, 1, 0], [-60, -60, -120, 0]),
        ([1 << 60, 1 << 52, 0, 0], [-60, -60, -120, 0]),
        ([1, 1, 0, 0], [90, 0, 0, 0]),
        ([1, 0, 0, 0], [0, 32767, 0, 0]),
    ]
    p = torch.tensor([a for a, _ in rows], dtype=torch.int64, device="cuda")
    e = torch.tensor([b for _, b in rows], dtype=torch.int16, device="cuda")
    y = torch.empty(len(rows), dtype=torch.bfloat16, device="cuda")
    merge(p, e, y)
    actual = words(y)
    expected = [0x3F80, 0x3F80, 0xBF80, 0x0001, 0x8000, 0x0002, 0, 0x3F80, 0x3F82, 0x7F80,
                0x3F81, 0x3F81, 0x3F80, 0x7FC0, 0x7FC0]
    if actual != expected:
        raise AssertionError(f"merge controls {actual}, expected {expected}")
    return actual


def wide_controls():
    x = torch.zeros((5, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((1, 128), device="cuda", dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([2**60, 1, -(2**60)], device="cuda", dtype=torch.bfloat16)
    x[1, :3] = -x[0, :3]
    x[2, :3] = torch.tensor([2**80, 1, -(2**80)], device="cuda", dtype=torch.bfloat16)
    x[3, :3] = torch.tensor([2**60, 0, -(2**60)], device="cuda", dtype=torch.bfloat16)
    x[4, 0] = float("nan")
    partial, exponent = allocations(len(x), len(weight), x.shape[1], 64, wide=True)
    out = torch.empty((len(x), len(weight)), device="cuda", dtype=torch.bfloat16)
    launch(x, weight, partial, exponent, 64, wide=True)
    merge(partial, exponent, out, wide=True)
    result = [row[0] for row in words(out)]
    expected = [0x3F80, 0xBF80, 0x7FC0, 0, 0x7FC0]
    if result != expected:
        raise AssertionError(f"wide tile controls {result}, expected {expected}")
    return result


def randomized_merge_control(*, wide=False):
    rng = random.Random(20261207)
    comparisons = 0
    for tiles in ((1, 4, 16, 64, 128, 256) if wide else (1, 4, 16, 64, 128)):
        partial, scales, expected = [], [], []
        limit = (127 if wide else min(63, 64 - (tiles - 1).bit_length()))
        for _ in range(128):
            base = rng.randrange(-266, 130)
            values = [rng.choice((-1, 1)) * rng.getrandbits(rng.randrange(0, 64)) for _ in range(tiles)]
            shifts = [
                rng.randrange(0, max(0, min(limit, 127 - (tiles - 1).bit_length() - abs(value).bit_length())) + 1)
                for value in values
            ]
            partial.append(values)
            scales.append([base + shift for shift in shifts])
            expected.append(round_scaled_bf16(sum(value << shift for value, shift in zip(values, shifts, strict=True)), base))
        y = torch.empty((len(partial),), dtype=torch.bfloat16, device="cuda")
        merge(torch.tensor(partial, dtype=torch.int64, device="cuda"),
              torch.tensor(scales, dtype=torch.int16, device="cuda"), y, wide=wide)
        actual = words(y)
        if actual != expected:
            index = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
            raise AssertionError(f"{tiles} tiles, case {index}: got {actual[index]:04x}, wanted {expected[index]:04x}")
        comparisons += len(actual)
    return comparisons


def admit_descriptor(x, weight):
    """Recognize the limited offline diagnostic descriptor before capture."""
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("expected two matrices")
    m, k = x.shape
    n, weight_k = weight.shape
    if (m not in (1, 2, 4, 8, 32) or k not in (2048, 4096, 8192)
            or n not in (128, 256, 512) or k != weight_k):
        raise ValueError("shape outside exact-decode diagnostic descriptor")
    if (not x.is_cuda or x.device != weight.device or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("expected same-device contiguous BF16 tensors")


def copy_with_offset(value, offset):
    buffer = torch.empty(value.numel() + offset, dtype=value.dtype, device="cuda")
    destination = buffer[offset:].view(value.shape)
    destination.copy_(value)
    return destination


def held_out(cpu_weight, chunk, exact_bound, wide):
    """Exercise changed addresses and peers with independently chosen rows."""
    n, k = cpu_weight.shape
    rng = torch.Generator().manual_seed(849301)
    focal = torch.randn((4, k), generator=rng).bfloat16()
    focal[1] = focal[1].abs()
    focal[2, 1::2] *= 2**-9
    focal[3, :k // 2] = 0
    weight_bits = words(cpu_weight)
    truth = [[exact_dot_bf16(row, column) for column in weight_bits] for row in words(focal)]
    digests = [hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest() for row in focal]
    comparisons = []
    for m, offset in ((1, 0), (2, 1), (4, 7), (8, 16), (32, 31)):
        weight = copy_with_offset(cpu_weight, offset)
        x = copy_with_offset(torch.randn((m, k), generator=rng).bfloat16(), offset)
        admit_descriptor(x, weight)
        partial, exponents = allocations(m, n, k, chunk, wide=wide)
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        stock = torch.empty_like(out)

        def candidate():
            launch(x, weight, partial, exponents, chunk, exact_bound=exact_bound, wide=wide)
            merge(partial, exponents, out, wide=wide)

        candidate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidate()
        for case, row in enumerate(focal):
            for pos in sorted({0, m // 2, m - 1}):
                x[pos].copy_(row)
                graph.replay()
                before = words(out[pos])
                original = words(torch.mm(x, weight.T, out=stock)[pos])
                x.mul_(8)
                x[pos].copy_(row)
                graph.replay()
                after = words(out[pos])
                candidate()
                eager = words(out[pos])
                differences = [
                    {"column": col, "stock": wrong, "exact": exact}
                    for col, (wrong, exact) in enumerate(zip(original, truth[case], strict=True))
                    if wrong != exact
                ]
                candidate_differences = []
                for col, (got, exact) in enumerate(zip(after, truth[case], strict=True)):
                    if got != exact:
                        powers = exponents[pos, col].tolist()
                        host = merge_row([partial[pos, col].tolist()], [powers])[0]
                        candidate_differences.append({
                            "column": col, "candidate": got, "exact": exact,
                            "host_merge": host, "rejected_tiles": powers.count(32767),
                        })
                comparisons.append({
                    "m": m, "case": case, "position": pos, "storage_offset": offset,
                    "focal_sha256": digests[case],
                    "exact_errors": sum(a != b for a, b in zip(after, truth[case], strict=True)),
                    "peer_errors": sum(a != b for a, b in zip(after, before, strict=True)),
                    "graph_errors": sum(a != b for a, b in zip(after, eager, strict=True)),
                    "stock_differences": differences, "candidate_differences": candidate_differences,
                })
                x.copy_(torch.randn((m, k), generator=rng).bfloat16())
    return comparisons


def screen(cpu_weight, exact_bound, wide):
    weight = cpu_weight.cuda()
    n, k = weight.shape
    rng = torch.Generator().manual_seed(1832)
    focal, changed = torch.randn((2, k), generator=rng).bfloat16()
    focal_bits = words(focal)
    expected = [exact_dot_bf16(focal_bits, column) for column in words(cpu_weight)]
    reports = []
    for m in (1, 2, 4, 8, 32):
        x = torch.randn((m, k), generator=rng).to(device="cuda", dtype=torch.bfloat16)
        stock = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        admit_descriptor(x, weight)
        partial, exponents = allocations(m, n, k, 128, wide=wide)
        result = torch.empty_like(stock)

        def candidate():
            launch(x, weight, partial, exponents, 128, exact_bound=exact_bound, wide=wide)
            merge(partial, exponents, result, wide=wide)

        def control():
            torch.mm(x, weight.T, out=stock)

        candidate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidate()
        control()
        stock_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stock_graph):
            control()
        positions = []
        for pos in sorted({0, m // 2, m - 1}):
            x[pos].copy_(focal)
            graph.replay()
            observed = words(result[pos])
            control()
            stock_words = words(stock[pos])
            candidate()
            eager = words(result[pos])
            x[pos].copy_(changed)
            graph.replay()
            positions.append({
                "position": pos, "exact_errors": sum(a != b for a, b in zip(observed, expected, strict=True)),
                "graph_errors": sum(a != b for a, b in zip(observed, eager, strict=True)),
                "stock_exact_errors": sum(a != b for a, b in zip(stock_words, expected, strict=True)),
                "changed_input": words(result[pos]) != observed,
            })
        reports.append({
            "rows": m, "checks": positions, "candidate_ms": ms(candidate), "stock_ms": ms(control),
            "candidate_graph_ms": ms(graph.replay), "stock_graph_ms": ms(stock_graph.replay),
            "rejected_cells": int((result.view(torch.int16) == 0x7FC0).sum().item()),
        })
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--holdout-chunk", choices=(64, 128), type=int, default=128)
    parser.add_argument("--exact-tile-bound", action="store_true")
    parser.add_argument("--wide-tiles", action="store_true")
    args = parser.parse_args()
    if args.wide_tiles and args.exact_tile_bound:
        parser.error("choose one tile admission mode")
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    result = {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "controls": controls(),
              "randomized_merge_comparisons": randomized_merge_control(),
              "holdout_chunk": args.holdout_chunk if args.holdout else None,
              "exact_tile_bound": args.exact_tile_bound, "wide_tiles": args.wide_tiles, "panels": {}}
    if args.wide_tiles:
        result["wide_controls"] = wide_controls()
        result["wide_randomized_merge_comparisons"] = randomized_merge_control(wide=True)
    names = [
        ("4.attn_hyper_connection.input_mix_weight_down.weight", 0, 256, None),
        ("3.mlp.shared_expert.gate_proj.weight", 0, 256, None),
    ]
    if args.holdout:
        names += [
            ("3.mlp_hyper_connection.input_mix_weight_down.weight", 0, 256, None),
            ("0.linear_attn.out_proj.weight", 0, 256, None),
            ("0.linear_attn.out_proj.weight", 0, 256, (0, 2048)),
            ("0.linear_attn.out_proj.weight", 0, 256, (2048, 4096)),
            ("3.self_attn.q_proj.weight", 0, 256, None),
            ("3.self_attn.k_proj.weight", 0, 256, None),
            ("3.self_attn.indexer.index_qk_proj.weight", 0, 256, None),
            ("3.self_attn.indexer.index_qk_proj.weight", 512, 640, None),
        ]
    for suffix, lo, hi, columns in names:
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            source = shard.get_slice(name)
            start, end = columns or (0, source.get_shape()[1])
            w = source[lo:hi, start:end].contiguous()
        if w.dtype != torch.bfloat16 or w.shape[1] not in (2048, 4096, 8192):
            raise ValueError("unsupported checkpoint descriptor")
        key = f"{name}[{lo}:{hi},{start}:{end}]" if args.holdout else name
        result["panels"][key] = {"comparisons": held_out(w, args.holdout_chunk, args.exact_tile_bound, args.wide_tiles)
                                 if args.holdout else screen(w, args.exact_tile_bound, args.wide_tiles),
                                 "shape": list(w.shape),
                                 "sha256": hashlib.sha256(w.view(torch.uint8).numpy().tobytes()).hexdigest()}
    print(json.dumps(result, indent=2))
    if args.holdout:
        if any(c["exact_errors"] or c["graph_errors"] or c["peer_errors"]
               for p in result["panels"].values() for c in p["comparisons"]):
            raise SystemExit(1)
    elif any(c["exact_errors"] or c["graph_errors"] or not c["changed_input"]
           for p in result["panels"].values() for r in p["comparisons"] for c in r["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Exact BF16-by-packed-MXFP4 dot products, rounded once to BF16."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
import triton
import triton.language as tl

from bf16_integer_decode import merge, round_words
from bf16_integer_tiles import ms
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import _decode, round_scaled_bf16
from qwen_r9700_lab.conformance_reference import unpack_mxfp4

KEYS = (
    "model.language_model.layers.4.mlp.experts.0.gate_proj",
    "model.language_model.layers.11.mlp.experts.64.down_proj",
)


@triton.jit
def packed_product(x, w, scales, cell, inner, n: tl.constexpr, k: tl.constexpr):
    row = cell // n
    col = cell % n
    lhs = tl.load(x + row * k + inner).to(tl.int32)
    packed = tl.load(w + col * (k // 2) + inner // 2).to(tl.int32)
    scale = tl.load(scales + col * (k // 32) + inner // 32).to(tl.int32)
    return decode_product(lhs, packed, scale, inner)


@triton.jit
def fp4_integer(packed, inner):
    code = (packed >> ((inner & 1) * 4)) & 15
    fp4 = code & 7
    # E2M1 magnitudes on a half-unit lattice: 0, 1, 2, 3, 4, 6, 8, 12.
    magnitude = tl.where(fp4 < 4, fp4, (4 + 2 * (fp4 & 1)) << (((fp4 >> 1) - 2) & 1))
    return tl.where((code & 8) != 0, -magnitude, magnitude)


@triton.jit
def decode_product(lhs, packed, scale, inner):
    wm = fp4_integer(packed, inner)
    xe = (lhs >> 7) & 255
    xm = (lhs & 127) + tl.where(xe != 0, 128, 0)
    product = (tl.where(lhs < 0, -xm, xm) * wm).to(tl.int64)
    power = tl.maximum(xe, 1) + scale - 262
    return product, power, (xe == 255) | (scale == 255)


@triton.jit
def staged_groups(x, w, scales, sums, powers, n: tl.constexpr, k: tl.constexpr):
    cell = tl.program_id(0)
    block = tl.program_id(1)
    inner = block * 32 + tl.arange(0, 32)
    product, power, invalid = packed_product(x, w, scales, cell, inner, n, k)
    base = tl.min(tl.where(product != 0, power, 256), axis=0)
    top = tl.max(tl.where(product != 0, power, -512), axis=0)
    # 12 product bits + 5 reduction bits + 46 alignment bits <= 63.
    shift = tl.minimum(tl.maximum(power - base, 0), 46)
    subtotal = tl.sum(product << shift, axis=0)
    pos = cell * (k // 32) + block
    tl.store(sums + pos, subtotal)
    tl.store(powers + pos, tl.where((tl.sum(invalid.to(tl.int32), axis=0) != 0) | (top - base > 46),
                                   32767, base))


@triton.jit
def reduce_rounded(product, power, base, aligned_base, narrow, axis: tl.constexpr):
    shift = tl.minimum(tl.maximum(power - aligned_base, 0), 63)
    if narrow:
        # 12 product bits + 11 reduction bits + 40 alignment bits <= 63.
        value = tl.sum(product << shift, axis=axis)
        word = round_words((value >> 63).to(tl.uint64), value.to(tl.uint64), base)
    else:
        limb_mask = tl.full((), 0xFFFFFFFF, tl.uint64)
        low = tl.sum((product.to(tl.uint64) << shift) & limb_mask, axis=axis)
        high = tl.sum(tl.where(shift <= 32, product >> ((32 - shift) & 63),
                               product << ((shift - 32) & 63)), axis=axis)
        upper = high + (low >> 32).to(tl.int64)
        word = round_words((upper >> 32).to(tl.uint64),
                           (upper.to(tl.uint64) << 32) | (low & limb_mask), base)
    return word


@triton.jit
def fused_cells(x, w, scales, output, n: tl.constexpr, k: tl.constexpr):
    cell = tl.program_id(0)
    product, power, invalid = packed_product(x, w, scales, cell, tl.arange(0, k), n, k)
    base = tl.min(tl.where(product != 0, power, 256), axis=0)
    top = tl.max(tl.where(product != 0, power, -512), axis=0)
    word = reduce_rounded(product, power, base, base, top - base <= 40, 0)
    valid = (top - base <= 63) & (tl.sum(invalid.to(tl.int32), axis=0) == 0)
    tl.store(output + cell, tl.where(valid, word, 0x7FC0))


@triton.jit
def fused_columns(x, w, scales, output, n: tl.constexpr, k: tl.constexpr, bn: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * bn + tl.arange(0, bn)
    inner = tl.arange(0, k)
    lhs = tl.load(x + row * k + inner).to(tl.int32)
    packed = tl.load(w + col[:, None] * (k // 2) + inner[None, :] // 2).to(tl.int32)
    scale = tl.load(scales + col[:, None] * (k // 32) + inner[None, :] // 32).to(tl.int32)
    product, power, invalid = decode_product(lhs[None, :], packed, scale, inner[None, :])
    base = tl.min(tl.where(product != 0, power, 256), axis=1)
    top = tl.max(tl.where(product != 0, power, -512), axis=1)
    narrow = tl.max(top - base, axis=0) <= 40
    word = reduce_rounded(product, power, base, base[:, None], narrow, 1)
    valid = (top - base <= 63) & (tl.sum(invalid.to(tl.int32), axis=1) == 0)
    tl.store(output + row * n + col, tl.where(valid, word, 0x7FC0))


def oracle(lhs, weight):
    # The existing independent nibble table decodes MXFP4 to exact binary64
    # values. Python integer accumulation preserves all BF16 activation bits.
    terms = []
    for raw, w in zip(lhs, weight, strict=True):
        sig, exponent = _decode(raw)
        num, den = float(w).as_integer_ratio()
        terms.append((sig * num, exponent - (den.bit_length() - 1)))
    base = min(power for _, power in terms)
    return round_scaled_bf16(sum(value << (power - base) for value, power in terms), base)


def panel(cpu_x, cpu_w, cpu_scales, tile_screen, confirm):
    m, k = cpu_x.shape
    n = len(cpu_w)
    if m not in (1, 8, 64) or n != 128 or k not in (512, 2048):
        raise ValueError("unsupported qualification geometry")
    x, w, scales = cpu_x.cuda(), cpu_w.cuda(), cpu_scales.cuda()
    unpacked = unpack_mxfp4(cpu_w.numpy(), cpu_scales.numpy(), dtype="float64")
    dense = torch.from_numpy(unpacked).to(device=x.device, dtype=x.dtype)
    if not torch.equal(dense.cpu().double(), torch.from_numpy(unpacked)):
        raise RuntimeError("dense comparison weights are not exactly representable in BF16")
    result = torch.empty((m, n), dtype=x.dtype, device=x.device)
    stock = torch.empty_like(result)
    partials = torch.empty((m, n, k // 32), dtype=torch.int64, device=x.device)
    powers = torch.empty_like(partials, dtype=torch.int16)

    def staged():
        staged_groups[(m*n, k // 32)](x.view(torch.int16), w, scales, partials, powers, n, k, num_warps=1)
        merge(partials, powers, result, wide=True)

    def fused():
        fused_cells[(m*n,)](x.view(torch.int16), w, scales, result.view(torch.int16), n, k, num_warps=4)

    def dense_control():
        torch.mm(x, dense.T, out=stock)

    staged()
    expected = result.view(torch.int16).clone()
    fused()
    if not torch.equal(expected, result.view(torch.int16)) or not torch.isfinite(result).all():
        raise RuntimeError("fused and staged admitted outputs must match")
    rows = sorted({0, min(1, m - 1), m // 2, m - 1})
    cols = (0, 1, n // 2, n - 1)
    actual = words(result)
    raw = words(cpu_x)
    checked = 0
    for row in rows:
        for col in cols:
            if actual[row][col] != oracle(raw[row], unpacked[col]):
                raise RuntimeError("independent checkpoint oracle mismatch")
            checked += 1

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused()
    x[0].neg_()
    graph.replay()
    if torch.equal(expected[0], result.view(torch.int16)[0]):
        raise RuntimeError("graph did not observe the changed row")
    x[0].neg_()
    graph.replay()
    if not torch.equal(expected, result.view(torch.int16)):
        raise RuntimeError("restored graph output mismatch")
    old_scale = scales[0, 0].clone()
    scales[0, 0] = 255
    for operation in (staged, fused):
        operation()
        if not (result.view(torch.int16)[:, 0] == 0x7FC0).all():
            raise RuntimeError("nonfinite scale failed rejection")
        if not torch.equal(expected[:, 1:], result.view(torch.int16)[:, 1:]):
            raise RuntimeError("nonfinite scale contaminated another output")
    scales[0, 0].copy_(old_scale)
    schedules = []
    if tile_screen:
        cases = ((1, 4), (1, 2), (2, 4), (4, 4), (4, 8), (1, 4))
        if confirm:
            cases = ((1, 4), (1, 2), (4, 4), (1, 2), (1, 4))
        for columns, warps in cases:
            def operation():
                if columns == 1:
                    fused_cells[(m*n,)](x.view(torch.int16), w, scales, result.view(torch.int16),
                                       n, k, num_warps=warps)
                else:
                    fused_columns[(m, n // columns)](x.view(torch.int16), w, scales, result.view(torch.int16),
                                                      n, k, columns, num_warps=warps)

            operation()
            if not torch.equal(expected, result.view(torch.int16)):
                raise RuntimeError(f"column tile exactness mismatch {columns, warps}")
            candidate_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(candidate_graph):
                operation()
            candidate_graph.replay()
            if not torch.equal(expected, result.view(torch.int16)):
                raise RuntimeError("candidate graph changed the exact result")
            schedules.append(dict(columns=columns, warps=warps, device_ms=ms(operation),
                                  graph_ms=ms(candidate_graph.replay)))
    return dict(schedules=schedules, m=m, n=n, k=k, raw_word_comparisons=m*n, oracle_checks=checked,
                staged_ms=ms(staged), fused_ms=ms(fused), graph_ms=ms(graph.replay),
                dense_bf16_ms=ms(dense_control))


def boundary_controls():
    spans = (0, 40, 41, 46, 47, 63, 64)
    k = 512
    rows = len(spans) + 2
    x = torch.zeros((rows, k), dtype=torch.bfloat16)
    for row, span in enumerate(spans):
        x[row, :3] = torch.tensor([2**span, 1, -(2**span)], dtype=x.dtype)
    x[-2, 0] = float("inf")
    x[-1, 0] = -2.0**-133
    w = torch.full((1, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, k // 32), 127, dtype=torch.uint8, device=w.device)
    scales[0, 1] = 126
    x[-1, 32] = x[-1, 0]
    x[-1, 0] = 0
    xd = x.cuda().view(torch.int16)
    result = torch.empty((rows, 1), dtype=x.dtype, device=w.device)
    partials = torch.empty((rows, 1, k // 32), dtype=torch.int64, device=w.device)
    powers = torch.empty_like(partials, dtype=torch.int16)
    fused_cells[(rows,)](xd, w, scales, result.view(torch.int16), 1, k, num_warps=4)
    fused = [v[0] for v in words(result)]
    staged_groups[(rows, k // 32)](xd, w, scales, partials, powers, 1, k, num_warps=1)
    merge(partials, powers, result, wide=True)
    staged = [v[0] for v in words(result)]
    decoded = unpack_mxfp4(w.cpu().numpy(), scales.cpu().numpy(), dtype="float64")[0]
    truth = [oracle(row, decoded) if i != len(spans) else 0x7FC0
             for i, row in enumerate(words(x))]
    expected_fused = [word if span <= 63 else 0x7FC0 for word, span in zip(truth, spans)] + truth[-2:]
    expected_staged = [word if span <= 46 else 0x7FC0 for word, span in zip(truth, spans)] + truth[-2:]
    if fused != expected_fused or staged != expected_staged:
        raise RuntimeError("MXFP4 width or rounding boundary mismatch")
    return dict(spans=spans, fused=fused, staged=staged)


def tile_boundary_control():
    # The same tile contains a narrow, a wide, an out-of-range and an invalid column.
    k, n = 512, 4
    x = torch.zeros((1, k), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 1
    x[0, 32] = -1
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device=x.device)
    scales = torch.full((n, k // 32), 127, dtype=torch.uint8, device=x.device)
    scales[:, 1] = torch.tensor([127, 190, 191, 255], dtype=torch.uint8, device=x.device)
    output = torch.empty((1, n), dtype=x.dtype, device=x.device)
    expected = [0, 0xDF00, 0x7FC0, 0x7FC0]
    for columns in (2, 4):
        fused_columns[(1, n // columns)](x.view(torch.int16), w, scales, output.view(torch.int16),
                                          n, k, columns, num_warps=4)
        if words(output)[0] != expected:
            raise RuntimeError("mixed-width column tile did not preserve per-column rejection")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--tile-screen", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm and not args.tile_screen:
        parser.error("--confirm requires --tile-screen")
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    raw_index = (args.checkpoint_root / "model.safetensors.index.json").read_bytes()
    idx = json.loads(raw_index)["weight_map"]
    print(json.dumps(dict(index_sha256=hashlib.sha256(raw_index).hexdigest(),
                          boundaries=boundary_controls(), tile_boundaries=tile_boundary_control())), flush=True)
    for key in KEYS:
        wn, sn = key + ".weight", key + ".weight_scale"
        with safe_open(args.checkpoint_root / idx[wn], framework="pt", device="cpu") as file:
            w = file.get_slice(wn)[:128].contiguous()
        with safe_open(args.checkpoint_root / idx[sn], framework="pt", device="cpu") as file:
            scales = file.get_slice(sn)[:128].contiguous()
        for m in ((64,) if args.confirm else (1, 8, 64) if args.tile_screen else (8, 64)):
            x = torch.randn((m, 2*w.shape[1]), generator=torch.Generator().manual_seed(5141)).bfloat16()
            print(json.dumps(dict(weight=key, **panel(x, w, scales, args.tile_screen, args.confirm))), flush=True)


if __name__ == "__main__":
    main()

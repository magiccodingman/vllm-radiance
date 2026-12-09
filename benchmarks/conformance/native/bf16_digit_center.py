"""Measure a signed radix-128 integer center on bounded gfx1201 fixtures."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_digit_epilogue import certify
from bf16_integer_decode import high_bit
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_truncated_certificate import truncate


@triton.jit
def digit_center(x, w, out, m, n: tl.constexpr, k: tl.constexpr,
                 bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
                 am=None, bm_meta=None, indices=None, count=None,
                 capacity: tl.constexpr = 0, fuse: tl.constexpr = False,
                 omit_low_product: tl.constexpr = False,
                 group_m: tl.constexpr = 0, loop_unroll: tl.constexpr = 1, transposed_weight: tl.constexpr = False,
                 compact_center: tl.constexpr = False, shift_stats=None,
                 first_diagonal: tl.constexpr = 0, last_diagonal: tl.constexpr = 4):
    if group_m:
        pid = tl.program_id(0)
        n_tiles: tl.constexpr = n // bn
        group_span: tl.constexpr = group_m * n_tiles
        first_m = (pid // group_span) * group_m
        active_m = tl.minimum(tl.cdiv(m, bm) - first_m, group_m)
        within_group = pid % group_span
        tile_m = first_m + within_group % active_m
        tile_n = within_group // active_m
    else:
        tile_m = tl.program_id(0)
        tile_n = tl.program_id(1)
    r = tile_m * bm + tl.arange(0, bm)
    c = tile_n * bn + tl.arange(0, bn)
    d0 = tl.full((bm, bn), 0, tl.int32)
    d1 = tl.full((bm, bn), 0, tl.int32)
    d2 = tl.full((bm, bn), 0, tl.int32)
    d3 = tl.full((bm, bn), 0, tl.int32)
    d4 = tl.full((bm, bn), 0, tl.int32)
    for block in tl.range(k // bk, loop_unroll_factor=loop_unroll):
        idx = block * bk + tl.arange(0, bk)
        ai = r[:, None] * k + idx[None, :]
        if transposed_weight:
            bi = idx[:, None] * n + c[None, :]
        else:
            bi = c[None, :] * k + idx[:, None]
        a0 = tl.load(x + ai, r[:, None] < m, 0)
        a1 = tl.load(x + m * k + ai, r[:, None] < m, 0)
        a2 = tl.load(x + 2 * m * k + ai, r[:, None] < m, 0)
        b0 = tl.load(w + bi)
        b1 = tl.load(w + n * k + bi)
        b2 = tl.load(w + 2 * n * k + bi)
        if first_diagonal <= 0 and last_diagonal >= 0 and not omit_low_product:
            d0 = tl.dot(a0, b0, d0, out_dtype=tl.int32)
        if first_diagonal <= 1 and last_diagonal >= 1:
            d1 = tl.dot(a0, b1, d1, out_dtype=tl.int32)
            d1 = tl.dot(a1, b0, d1, out_dtype=tl.int32)
        if first_diagonal <= 2 and last_diagonal >= 2:
            d2 = tl.dot(a0, b2, d2, out_dtype=tl.int32)
            d2 = tl.dot(a1, b1, d2, out_dtype=tl.int32)
            d2 = tl.dot(a2, b0, d2, out_dtype=tl.int32)
        if first_diagonal <= 3 and last_diagonal >= 3:
            d3 = tl.dot(a1, b2, d3, out_dtype=tl.int32)
            d3 = tl.dot(a2, b1, d3, out_dtype=tl.int32)
        if first_diagonal <= 4 and last_diagonal >= 4:
            d4 = tl.dot(a2, b2, d4, out_dtype=tl.int32)
    result = d0.to(tl.int64) + (d1.to(tl.int64) << 7) + (d2.to(tl.int64) << 14)
    result += (d3.to(tl.int64) << 21) + (d4.to(tl.int64) << 28)
    positions = r[:, None] * n + c[None, :]
    if fuse:
        flat = tl.reshape(positions, (bm * bn,))
        certify(tl.reshape(result, (bm * bn,)), am, bm_meta, out, indices, count,
                flat, flat < m * n, n, capacity)
    elif compact_center:
        tl.static_assert(k == 2048 and not omit_low_product)
        if shift_stats is None:
            shift = 22
        else:
            # 31 magnitude bits fit signed int32 after the shift.
            peak = tl.max(tl.max(tl.abs(result), axis=1), axis=0).to(tl.uint64)
            shift = tl.maximum(high_bit(peak) - 30, 0)
            tl.store(shift_stats + tile_m * (n // bn) + tile_n, shift)
        tl.store(out + positions, (result >> shift).to(tl.int32), r[:, None] < m)
    else:
        tl.store(out + positions, result, r[:, None] < m)


def pack(source):
    """Bounded diagnostic pack; reject before any float scaling."""
    data = source.float()
    peak = data.abs().amax(dim=1)
    if not bool(torch.isfinite(data).all()):
        raise ValueError("nonfinite input")
    if bool(((peak != 0) & ((peak < 2**-32) | (peak > 2**32))).any()):
        raise ValueError("row scale outside packing control range")
    powers = torch.frexp(peak).exponent - 21
    integers = torch.ldexp(data, -powers[:, None]).trunc().to(torch.int32)
    sign = torch.where(integers < 0, -1, 1)
    magnitude = integers.abs()
    digits = torch.stack([(((magnitude >> shift) & 127) * sign).to(torch.int8) for shift in (0, 7, 14)])
    return digits, powers.cpu().tolist(), integers.cpu().tolist()


def gpu_dot(a, b, out, tile, *, block_k=32, warps=4, stages=1,
            omit_low_product=False, group_m=0, loop_unroll=1, transposed_weight=False, compact_center=False, shift_stats=None, diagonals=(0, 4), waves_per_eu=0):
    _, m, k = a.shape
    n = b.shape[2 if transposed_weight else 1]
    bm, bn = tile
    if n % bn or k % block_k:
        raise ValueError("integer center requires complete N and K tiles")
    if compact_center and (k != 2048 or out.dtype != torch.int32 or omit_low_product):
        raise ValueError("compact center requires a full K2048 center and int32 storage")
    first, last = diagonals
    if not 0 <= first <= last <= 4:
        raise ValueError("invalid radix-128 diagonal range")
    if diagonals != (0, 4) and (compact_center or omit_low_product or out.dtype != torch.int64):
        raise ValueError("split diagonals require full-width exact partials")
    m_tiles, n_tiles = triton.cdiv(m, bm), n // bn
    if shift_stats is not None and (not compact_center or tile != (32, 64)
                                    or shift_stats.shape != (m_tiles, n_tiles)
                                    or shift_stats.dtype != torch.uint8 or not shift_stats.is_contiguous()
                                    or shift_stats.device != out.device):
        raise ValueError("adaptive compression requires one shift byte per 32x64 tile")
    grid = (m_tiles * n_tiles,) if group_m else (m_tiles, n_tiles)
    return digit_center[grid](
        a, b, out, m, n, k, bm, bn, block_k, omit_low_product=omit_low_product,
        group_m=group_m, loop_unroll=loop_unroll, transposed_weight=transposed_weight,
        compact_center=compact_center, shift_stats=shift_stats, first_diagonal=first, last_diagonal=last, num_warps=warps, num_stages=stages, waves_per_eu=waves_per_eu,
    )


def panel(cpu_weight, rows):
    n, k = cpu_weight.shape
    weight = cpu_weight.cuda()
    wd, powers, iw = pack(weight)
    for i, row in enumerate(words(cpu_weight[:16])):
        expect = truncate(row, 21).coarse
        if tuple(value << (powers[i] + 133) for value in iw[i]) != expect:
            raise AssertionError("weight integer packing disagreed with independent center")
    rng = torch.Generator().manual_seed(4107)
    results = []
    for m in rows:
        cpu_x = torch.randn((m, k), generator=rng).bfloat16()
        cpu_x[0, 1::2] *= 2**-9
        x = cpu_x.cuda()
        ad, scale, ix = pack(x)
        for i, row in enumerate(words(cpu_x[:4])):
            expect = truncate(row, 21).coarse
            if tuple(value << (scale[i] + 133) for value in ix[i]) != expect:
                raise AssertionError("activation integer packing disagreed with independent center")
        out = torch.empty((m, n), device="cuda", dtype=torch.int64)
        stock = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        focal = sorted({0, m // 2, m - 1})
        checks = [(i, j, sum(a * b for a, b in zip(ix[i], iw[j], strict=True)))
                  for i in focal for j in sorted({0, 1, n // 2, n - 1})]
        variants = []
        for tile in ((32, 64), (64, 64)):
            def center():
                gpu_dot(ad, wd, out, tile)

            center()
            for i, j, expected in checks:
                if int(out[i, j]) != expected:
                    raise AssertionError(f"integer center mismatch {tile} at {(i, j)}")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                center()
            before = out.clone()
            ad[0, 0, 0] ^= 1
            graph.replay()
            changed = not torch.equal(out[0], before[0])
            if not changed:
                raise AssertionError("changed digits did not affect the center")
            ad[0, 0, 0] ^= 1
            graph.replay()
            if not torch.equal(out, before):
                raise AssertionError("failed restored-input integer center replay")
            variants.append({"tile": tile, "checks": len(checks), "changed_control": changed,
                             "center_ms": ms(center), "graph_center_ms": ms(graph.replay)})
        results.append({"m": m, "n": n, "k": k, "variants": variants,
                        "stock_ms": ms(lambda: torch.mm(x, weight.T, out=stock)),
                        "explicit_digit_and_output_bytes": ad.numel() + wd.numel() + 8 * out.numel()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]

    def load(suffix):
        key = "model.language_model.layers." + suffix
        with safe_open(root / index[key], framework="pt", device="cpu") as shard:
            src = shard.get_slice(key)
            return src[:src.get_shape()[0] // 2].contiguous()

    families = {
        "gdn_qkvz_component_half_pack": ("4.linear_attn.in_proj_qkv.weight", "4.linear_attn.in_proj_z.weight"),
        "main_qkv_component_half_pack": ("3.self_attn.q_proj.weight", "3.self_attn.k_proj.weight",
                                         "3.self_attn.v_proj.weight"),
    }
    result = {}
    for name, keys in families.items():
        weights = torch.cat([load(key) for key in keys])
        if weights.dtype != torch.bfloat16 or weights.shape[1] != 2048 or len(weights) not in (4608, 6144):
            raise ValueError("unsupported surrogate packed descriptor")
        result[name] = {"weight_sha256": fingerprint(weights),
                        "measurements": panel(weights, (1, 32, 128, 512, 1424))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

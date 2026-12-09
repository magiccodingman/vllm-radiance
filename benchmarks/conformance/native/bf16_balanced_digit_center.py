"""Screen six-product balanced integer WMMA for certified BF16 centers."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_digit_center import gpu_dot, pack
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_truncated_certificate import truncate


@triton.jit
def balanced_center(a, b, out, m, n: tl.constexpr, k: tl.constexpr,
                    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, onchip: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    p0 = tl.full((bm, bn), 0, tl.int32)
    p1 = tl.full((bm, bn), 0, tl.int32)
    p2 = tl.full((bm, bn), 0, tl.int32)
    p01 = tl.full((bm, bn), 0, tl.int32)
    p02 = tl.full((bm, bn), 0, tl.int32)
    p12 = tl.full((bm, bn), 0, tl.int32)
    for block in range(k // bk):
        inner = block * bk + tl.arange(0, bk)
        ai = rows[:, None] * k + inner[None, :]
        bi = cols[None, :] * k + inner[:, None]
        a0 = tl.load(a + ai, rows[:, None] < m, 0)
        a1 = tl.load(a + m * k + ai, rows[:, None] < m, 0)
        a2 = tl.load(a + 2 * m * k + ai, rows[:, None] < m, 0)
        b0 = tl.load(b + bi)
        b1 = tl.load(b + n * k + bi)
        b2 = tl.load(b + 2 * n * k + bi)
        if onchip:
            a01 = (a0 + a1).to(tl.int8)
            a02 = (a0 + a2).to(tl.int8)
            a12 = (a1 + a2).to(tl.int8)
            b01 = (b0 + b1).to(tl.int8)
            b02 = (b0 + b2).to(tl.int8)
            b12 = (b1 + b2).to(tl.int8)
        else:
            a01 = tl.load(a + 3 * m * k + ai, rows[:, None] < m, 0)
            a02 = tl.load(a + 4 * m * k + ai, rows[:, None] < m, 0)
            a12 = tl.load(a + 5 * m * k + ai, rows[:, None] < m, 0)
            b01 = tl.load(b + 3 * n * k + bi)
            b02 = tl.load(b + 4 * n * k + bi)
            b12 = tl.load(b + 5 * n * k + bi)
        p0 = tl.dot(a0, b0, p0, out_dtype=tl.int32)
        p1 = tl.dot(a1, b1, p1, out_dtype=tl.int32)
        p2 = tl.dot(a2, b2, p2, out_dtype=tl.int32)
        p01 = tl.dot(a01, b01, p01, out_dtype=tl.int32)
        p02 = tl.dot(a02, b02, p02, out_dtype=tl.int32)
        p12 = tl.dot(a12, b12, p12, out_dtype=tl.int32)
    d1 = p01 - p0 - p1
    d2 = p02 - p0 - p2 + p1
    d3 = p12 - p1 - p2
    result = p0.to(tl.int64) + (d1.to(tl.int64) << 7) + (d2.to(tl.int64) << 14)
    result += (d3.to(tl.int64) << 21) + (p2.to(tl.int64) << 28)
    tl.store(out + rows[:, None] * n + cols[None, :], result, rows[:, None] < m)


def prepare(source):
    value = source.float()
    peak = value.abs().amax(dim=1)
    if not bool(torch.isfinite(value).all()):
        raise ValueError("nonfinite input")
    if bool(((peak != 0) & ((peak < 2**-32) | (peak > 2**32))).any()):
        raise ValueError("row scale outside packing control range")
    powers = torch.frexp(peak).exponent - 20
    scaled_peak = torch.ldexp(peak, -powers).trunc().to(torch.int32)
    powers += (scaled_peak > 63 * (1 + 128 + 128**2)).to(torch.int32)
    integer = torch.ldexp(value, -powers[:, None]).trunc().to(torch.int32)
    d0 = ((integer + 64) & 127) - 64
    high = (integer - d0) >> 7
    d1 = ((high + 64) & 127) - 64
    d2 = (high - d1) >> 7
    return torch.stack([d0, d1, d2, d0 + d1, d0 + d2, d1 + d2]).to(torch.int8), powers, integer


def run_digit_center(a, b, out, tile):
    _, m, k = a.shape
    n = b.shape[1]
    bm, bn = tile
    balanced_center[(triton.cdiv(m, bm), n // bn)](a, b, out, m, n, k, bm, bn, 32, a.shape[0] == 3,
                                                 num_stages=1, num_warps=4)


def check_packing(source, data, powers, integer, positions):
    for i in positions:
        packed = data[:, i, :].cpu().to(torch.int32)
        if not torch.equal(packed[0] + 128 * packed[1] + 128**2 * packed[2], integer[i].cpu()):
            raise AssertionError("balanced digits fail reconstruction")
        if not torch.equal(packed[3:], torch.stack([packed[0] + packed[1], packed[0] + packed[2],
                                                   packed[1] + packed[2]])):
            raise AssertionError("balanced digit sums disagree")
        p = int(powers[i])
        ref = truncate(words(source[i:i + 1])[0], 20, balanced=True).coarse
        if tuple(value << (p + 133) for value in integer[i].tolist()) != ref:
            raise AssertionError("pack disagreed with independent truncation")


def panel(cpu_weight):
    n, k = cpu_weight.shape
    w = cpu_weight.cuda()
    wb, wp, wi = prepare(w)
    wd, _, _ = pack(w)
    wc = wb[:3].clone()
    selected = sorted({0, 1, n // 2, n - 1})
    check_packing(cpu_weight, wb, wp, wi, selected)
    rng = torch.Generator().manual_seed(4107)
    result = []
    for m in (1, 32, 128, 512, 1424):
        cpu = torch.randn((m, k), generator=rng).bfloat16()
        cpu[0, 1::2] *= 2**-9
        x = cpu.cuda()
        xb, xp, xi = prepare(x)
        xd, _, _ = pack(x)
        xc = xb[:3].clone()
        positions = sorted({0, m // 2, m - 1})
        check_packing(cpu, xb, xp, xi, positions)
        y = torch.empty((m, n), device="cuda", dtype=torch.int64)
        old = torch.empty_like(y)
        stock = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        variants = []
        for tile in ((32, 64), (64, 64)):
            def new():
                run_digit_center(xb, wb, y, tile)

            new()
            reference = y.clone()
            run_digit_center(xc, wc, y, tile)
            if not torch.equal(y, reference):
                raise AssertionError("on-chip digit sums changed the output")
            for i in positions:
                for j in selected:
                    expected = sum(a * b for a, b in zip(xi[i].tolist(), wi[j].tolist(), strict=True))
                    if int(y[i, j]) != expected:
                        raise AssertionError("six-product center disagrees with integer dot")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                new()
            before = y.clone()
            original = xb[:, 0, 0].clone()
            xb[:, 0, 0].zero_()
            graph.replay()
            changed = not torch.equal(y[0], before[0])
            xb[:, 0, 0].copy_(original)
            graph.replay()
            if not changed or not torch.equal(y, before):
                raise AssertionError("changed/restored balanced center control failed")
            variants.append({"tile": tile, "checks": len(positions) * len(selected),
                             "balanced_ms": ms(new), "nine_product_ms": ms(lambda: gpu_dot(xd, wd, old, tile)),
                             "balanced_graph_ms": ms(graph.replay),
                             "onchip_ms": ms(lambda: run_digit_center(xc, wc, y, tile))})
        result.append({"m": m, "n": n, "k": k, "variants": variants,
                       "stock_ms": ms(lambda: torch.mm(x, w.T, out=stock)),
                       "balanced_digit_and_output_bytes": xb.numel() + wb.numel() + 8 * y.numel(),
                       "onchip_digit_and_output_bytes": xc.numel() + wc.numel() + 8 * y.numel()})
    return result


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
        w = torch.cat([load(key) for key in keys])
        if w.dtype != torch.bfloat16 or w.shape[1] != 2048 or len(w) not in (4608, 6144):
            raise ValueError("unsupported surrogate packed descriptor")
        result[name] = {"weight_sha256": fingerprint(w), "measurements": panel(w)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

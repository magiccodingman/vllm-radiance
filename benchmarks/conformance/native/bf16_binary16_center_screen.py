"""Screen exact integer centers from bounded binary16 matrix partials."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from bf16_certified_digit_pipeline import Pipeline, load_checkpoint_weights
from bf16_digit_center import gpu_dot
from bf16_integer_tiles import ms


@triton.jit
def radix2048(source, output, cells: tl.constexpr, block: tl.constexpr):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    mask = pos < cells
    d0 = tl.load(source + pos, mask, 0).to(tl.int32)
    d1 = tl.load(source + cells + pos, mask, 0).to(tl.int32)
    d2 = tl.load(source + 2 * cells + pos, mask, 0).to(tl.int32)
    value = d0 + (d1 << 7) + (d2 << 14)
    high = (value + 1024) >> 11
    low = value - (high << 11)
    tl.store(output + pos, low.to(tl.float16), mask)
    tl.store(output + cells + pos, high.to(tl.float16), mask)


@triton.jit
def half_dot_center(a, b, out, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
                    bm: tl.constexpr, bn: tl.constexpr):
    tl.static_assert(k == 2048)
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    result = tl.full((bm, bn), 0, tl.int64)
    # Each K16 dot is bounded by 16 * 1024² = 2²⁴, exact in binary32.
    # Each integer partial covers at most 1024 products, so fits int32.
    for segment in range(2):
        p0 = tl.full((bm, bn), 0, tl.int32)
        p1 = tl.full((bm, bn), 0, tl.int32)
        p2 = tl.full((bm, bn), 0, tl.int32)
        p3 = tl.full((bm, bn), 0, tl.int32)
        for block in range(64):
            inner = segment * 1024 + block * 16 + tl.arange(0, 16)
            ai = rows[:, None] * k + inner[None, :]
            bi = cols[None, :] * k + inner[:, None]
            a0 = tl.load(a + ai, rows[:, None] < m, 0)
            a1 = tl.load(a + m * k + ai, rows[:, None] < m, 0)
            b0 = tl.load(b + bi, cols[None, :] < n, 0)
            b1 = tl.load(b + n * k + bi, cols[None, :] < n, 0)
            p0 += tl.dot(a0, b0, out_dtype=tl.float32).to(tl.int32)
            p1 += tl.dot(a0, b1, out_dtype=tl.float32).to(tl.int32)
            p2 += tl.dot(a1, b0, out_dtype=tl.float32).to(tl.int32)
            p3 += tl.dot(a1, b1, out_dtype=tl.float32).to(tl.int32)
        cross = p1.to(tl.int64) + p2.to(tl.int64)
        result += p0.to(tl.int64) + (cross << 11) + (p3.to(tl.int64) << 22)
    tl.store(out + rows[:, None] * n + cols[None, :], result,
             (rows[:, None] < m) & (cols[None, :] < n))


def convert(packed, out):
    cells = packed.shape[1] * packed.shape[2]
    radix2048[(triton.cdiv(cells, 256),)](packed, out, cells, 256)


def boundary_control():
    k = 2048
    values = (1024, -1024, 2**21 - 1, -(2**21 - 1))
    lhs = torch.tensor(values, dtype=torch.int32, device="cuda")[:, None].repeat(1, k)
    rhs = lhs.clone()
    rhs[3, 1::2].neg_()

    def encode(source):
        sign = torch.sign(source)
        magnitude = source.abs()
        packed = torch.stack([((magnitude >> shift) & 127) * sign for shift in (0, 7, 14)])
        output = torch.empty((2, *source.shape), dtype=torch.float16, device=source.device)
        convert(packed.to(torch.int8), output)
        return output

    out = torch.empty((len(values), len(values)), dtype=torch.int64, device=lhs.device)
    half_dot_center[(1, 1)](encode(lhs), encode(rhs), out, *out.shape, k, 16, 32,
                            num_warps=4, num_stages=1)
    expected = [[sum(i * j for i, j in zip(a, b, strict=True)) for b in rhs.tolist()]
                for a in lhs.tolist()]
    if out.tolist() != expected:
        raise RuntimeError("binary16 boundary control differs from Python integer products")
    return dict(boundary_cells=out.numel(), span=k, values=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    if args.boundary_only:
        print(json.dumps(boundary_control()))
        return
    w = load_checkpoint_weights(args.checkpoint_root, "gdn").cuda()
    n, k = w.shape
    generator = torch.Generator().manual_seed(78181)
    for m in (8, 1424):
        x = torch.randn((m, k), generator=generator, dtype=torch.bfloat16).cuda()
        pipeline = Pipeline(x, w)
        pipeline.packing()
        a = torch.empty((2, m, k), dtype=torch.float16, device=x.device)
        b = torch.empty((2, n, k), dtype=torch.float16, device=x.device)
        output = torch.empty_like(pipeline.center)
        convert(pipeline.digits, a)
        convert(pipeline.weight_digits, b)

        def int8_control():
            gpu_dot(pipeline.digits, pipeline.weight_digits, pipeline.center, (32, 64), block_k=128)

        int8_control()
        for bm, bn in ((16, 32), (32, 64)):
            def candidate():
                half_dot_center[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                    a, b, output, m, n, k, bm, bn, num_warps=4, num_stages=1,
                )

            candidate()
            if not torch.equal(output, pipeline.center):
                raise RuntimeError("binary16 center differs from the exact radix-128 control")
            print(json.dumps(dict(m=m, n=n, k=k, tile=(bm, bn), compared_words=output.numel(),
                                  binary16_ms=ms(candidate), int8_ms=ms(int8_control))), flush=True)


if __name__ == "__main__":
    main()

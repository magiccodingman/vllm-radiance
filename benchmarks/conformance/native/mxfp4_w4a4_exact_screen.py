"""Exact W4A4 calculation over prepared MXFP4 codes and exponent scales."""

import argparse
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
from mxfp4_w4a16_exact_screen import KEYS, fp4_integer, fused_cells, oracle
from qwen_r9700_lab.conformance_reference import unpack_mxfp4


@triton.jit
def group_dot(a, w, rows, cols, group, k: tl.constexpr):
    lane = tl.arange(0, 32)
    ai = rows[:, None] * (k // 2) + group * 16 + lane[None, :] // 2
    wi = cols[None, :] * (k // 2) + group * 16 + lane[:, None] // 2
    pa = tl.load(a + ai).to(tl.int32)
    pw = tl.load(w + wi).to(tl.int32)
    # Each product is at most 144 in magnitude; K32 stays below 2**13.
    return tl.dot(fp4_integer(pa, lane[None, :]).to(tl.int8),
                   fp4_integer(pw, lane[:, None]).to(tl.int8), out_dtype=tl.int32)


@triton.jit
def group_wmma(a, w, a_scale, w_scale, partial, powers,
               n: tl.constexpr, k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    value = group_dot(a, w, rows, cols, group, k)
    ea = tl.load(a_scale + rows * (k // 32) + group).to(tl.int32)
    ew = tl.load(w_scale + cols * (k // 32) + group).to(tl.int32)
    position = (rows[:, None] * n + cols[None, :]) * (k // 32) + group
    power = ea[:, None] + ew[None, :] - 256
    reject = (ea[:, None] == 255) | (ew[None, :] == 255)
    tl.store(partial + position, value.to(tl.int64))
    tl.store(powers + position, tl.where(reject, 32767, power))


@triton.jit
def range_sum(a, w, a_scale, w_scale, rows, cols, base_a, base_w,
              k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bits: tl.constexpr):
    if bits == 32:
        accumulator = tl.full((bm, bn), 0, tl.int32)
    else:
        accumulator = tl.full((bm, bn), 0, tl.int64)
    for group in range(k // 32):
        partial = group_dot(a, w, rows, cols, group, k)
        sa = tl.load(a_scale + rows * (k // 32) + group).to(tl.int32)
        sw = tl.load(w_scale + cols * (k // 32) + group).to(tl.int32)
        shift = sa[:, None] - base_a[:, None] + sw[None, :] - base_w[None, :]
        if bits == 32:
            accumulator += partial << tl.minimum(shift, 12)
        else:
            accumulator += partial.to(tl.int64) << tl.minimum(shift, 44)
    return accumulator.to(tl.int64)


@triton.jit
def fused_wmma(a, w, a_scale, w_scale, output, n: tl.constexpr, k: tl.constexpr,
               bm: tl.constexpr, bn: tl.constexpr, prefer32: tl.constexpr):
    tl.static_assert(k <= 2048)
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    groups = tl.arange(0, k // 32)
    ea = tl.load(a_scale + rows[:, None] * (k // 32) + groups[None, :]).to(tl.int32)
    ew = tl.load(w_scale + cols[:, None] * (k // 32) + groups[None, :]).to(tl.int32)
    base_a, top_a = tl.min(ea, axis=1), tl.max(ea, axis=1)
    base_w, top_w = tl.min(ew, axis=1), tl.max(ew, axis=1)
    da, dw = top_a - base_a, top_w - base_w
    # K2048 times 12² < 2**19. Up to 44 shifts fit signed int64.
    if prefer32:
        if tl.max(da, axis=0) + tl.max(dw, axis=0) <= 12:
            total = range_sum(a, w, a_scale, w_scale, rows, cols, base_a, base_w, k, bm, bn, 32)
        else:
            total = range_sum(a, w, a_scale, w_scale, rows, cols, base_a, base_w, k, bm, bn, 64)
    else:
        total = range_sum(a, w, a_scale, w_scale, rows, cols, base_a, base_w, k, bm, bn, 64)
    base = base_a[:, None] + base_w[None, :] - 256
    word = round_words((total >> 63).to(tl.uint64), total.to(tl.uint64), base)
    valid = ((top_a[:, None] != 255) & (top_w[None, :] != 255) &
             (da[:, None] + dw[None, :] <= 44))
    tl.store(output + rows[:, None] * n + cols[None, :], tl.where(valid, word, 0x7FC0))


def panel(cpu_x, cpu_xscale, cpu_w, cpu_wscale, storage_screen, fused_screen):
    m, half_k = cpu_x.shape
    n = cpu_w.shape[0]
    k = 2 * half_k
    if m not in (16, 64) or n != 256 or k not in (512, 2048):
        raise ValueError("unsupported qualification geometry")
    a, w = cpu_x.cuda(), cpu_w.cuda()
    ascale, wscale = cpu_xscale.cuda(), cpu_wscale.cuda()
    dense_x = unpack_mxfp4(cpu_x.numpy(), cpu_xscale.numpy(), dtype="float64")
    dense_w = unpack_mxfp4(cpu_w.numpy(), cpu_wscale.numpy(), dtype="float64")
    xa = torch.from_numpy(dense_x).to(device=a.device, dtype=torch.bfloat16)
    wa = torch.from_numpy(dense_w).to(device=a.device, dtype=torch.bfloat16)
    for dense, raw in ((xa, dense_x), (wa, dense_w)):
        if not torch.equal(dense.cpu().double(), torch.from_numpy(raw)):
            raise RuntimeError("example lacks an exact BF16 input control")
    output = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    dense_out = torch.empty_like(output)
    partial = torch.empty((m, n, k // 32), dtype=torch.int64, device=a.device)
    powers = torch.empty_like(partial, dtype=torch.int16)
    compact = torch.empty_like(partial, dtype=torch.int16) if storage_screen else None

    def accelerated(tile, scratch):
        bm, bn = tile
        compiled = group_wmma[(m // bm, n // bn, k // 32)](
            a, w, ascale, wscale, scratch, powers, n, k, bm, bn, num_warps=4,
        )
        merge(scratch, powers, output, wide=True)
        return compiled

    def fused(tile, prefer32):
        bm, bn = tile
        return fused_wmma[(m // bm, n // bn)](
            a, w, ascale, wscale, output.view(torch.int16), n, k, bm, bn, prefer32, num_warps=4,
        )

    def exact_control():
        fused_cells[(m*n,)](xa.view(torch.int16), w, wscale, output.view(torch.int16),
                             n, k, num_warps=4)

    def dense_control():
        torch.mm(xa, wa.T, out=dense_out)

    exact_control()
    reference = output.view(torch.int16).clone()
    if not torch.isfinite(output).all():
        raise RuntimeError("the exact W4A16 control rejected decoded activation operands")
    focal_words = words(xa)
    reference_words = words(output)
    selected_rows = (0, 1, m // 2, m - 1)
    selected_cols = (0, 1, n // 2, n - 1)
    for row in selected_rows:
        for col in selected_cols:
            if reference_words[row][col] != oracle(focal_words[row], dense_w[col]):
                raise RuntimeError("exact decoded activation control differs from independent oracle")
    timings = []
    cases = [((16, 32), partial), ((16, 64), partial), ((16, 32), partial)]
    if storage_screen:
        cases = [((16, 64), store) for store in (partial, compact, compact, partial)]
    for tile, scratch in cases:
        compiled = accelerated(tile, scratch)
        if not torch.equal(reference, output.view(torch.int16)):
            raise RuntimeError("integer WMMA output differs from exact packed control")
        assembly = compiled.asm.get("amdgcn", "")
        isa = sorted({l.strip().split()[0] for l in assembly.splitlines() if l.strip().startswith("v_wmma")})
        if not any("i32" in name for name in isa):
            raise RuntimeError("integer WMMA dispatch was not observed")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            accelerated(tile, scratch)
        saved = ascale[0, 0].clone()
        ascale[0, 0] = 255
        graph.replay()
        if not (output[0].view(torch.int16) == 0x7FC0).all():
            raise RuntimeError("activation scale 255 did not reject")
        if not torch.equal(reference[1:], output[1:].view(torch.int16)):
            raise RuntimeError("scale rejection changed other rows")
        ascale[0, 0].copy_(saved)
        graph.replay()
        if not torch.equal(reference, output.view(torch.int16)):
            raise RuntimeError("graph replay failed after restoring activation scale")
        timings.append(dict(tile=tile, observed_wmma=isa, scratch_bytes=scratch.numel()*(scratch.element_size() + 2),
                            eager_ms=ms(lambda: accelerated(tile, scratch)),
                            graph_ms=ms(graph.replay), exact_control_ms=ms(exact_control),
                            dense_bf16_ms=ms(dense_control)))
    fused_arms = []
    if fused_screen:
        for tile, prefer32 in (((16, 32), False), ((16, 64), False), ((16, 64), True)):
            compiled = fused(tile, prefer32)
            if not torch.equal(reference, output.view(torch.int16)):
                raise RuntimeError("fused W4A4 arithmetic differs from the exact control")
            isa = sorted({l.strip().split()[0] for l in compiled.asm["amdgcn"].splitlines()
                          if l.strip().startswith("v_wmma")})
            if not any("i32" in name for name in isa):
                raise RuntimeError("fused integer matrix core was not observed")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused(tile, prefer32)
            old = ascale[0, 0].clone()
            for poisoned in (190, 255):
                ascale[0, 0] = poisoned
                graph.replay()
                if not (output[0].view(torch.int16) == 0x7FC0).all():
                    raise RuntimeError("fused W4A4 scope violation was accepted")
                if not torch.equal(reference[1:], output[1:].view(torch.int16)):
                    raise RuntimeError("fused rejection contaminated other rows")
            ascale[0, 0].copy_(old)
            graph.replay()
            if not torch.equal(reference, output.view(torch.int16)):
                raise RuntimeError("fused graph failed restored input")
            rm, cn = tile
            row_ranges = cpu_xscale.to(torch.int16).amax(1) - cpu_xscale.to(torch.int16).amin(1)
            col_ranges = cpu_wscale.to(torch.int16).amax(1) - cpu_wscale.to(torch.int16).amin(1)
            envelope = row_ranges.reshape(-1, rm).amax(1)[:, None] + col_ranges.reshape(-1, cn).amax(1)[None, :]
            fused_arms.append(dict(tile=tile, prefer32=prefer32, observed_wmma=isa,
                                   int32_eligible_tiles=int((envelope <= 12).sum()),
                                   tile_count=envelope.numel(),
                                   staged_before_ms=ms(lambda: accelerated(tile, partial)),
                                   eager_ms=ms(lambda: fused(tile, prefer32)), graph_ms=ms(graph.replay),
                                   staged_after_ms=ms(lambda: accelerated(tile, partial))))
    return dict(m=m, n=n, k=k, oracle_checks=len(selected_rows)*len(selected_cols),
                raw_word_comparisons=m*n, scratch_bytes=partial.numel()*10, arms=timings, fused_arms=fused_arms)


def fused_boundaries():
    k, m, n = 512, 16, 32
    a = torch.full((m, k // 2), 0x72, dtype=torch.uint8, device="cuda")
    w = torch.full((n, k // 2), 0x6B, dtype=torch.uint8, device=a.device)
    sa = torch.full((m, k // 32), 88, dtype=torch.uint8, device=a.device)
    sw = torch.full((n, k // 32), 88, dtype=torch.uint8, device=a.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    part = torch.empty((m, n, k // 32), dtype=torch.int64, device=a.device)
    powers = torch.empty_like(part, dtype=torch.int16)
    values = []
    for span in (0, 12, 13, 44, 45):
        sa[0, 0] = 88 + span
        group_wmma[(1, 1, k // 32)](a, w, sa, sw, part, powers, n, k, m, n, num_warps=4)
        merge(part, powers, out, wide=True)
        expected = out.view(torch.int16).clone()
        if not torch.isfinite(out).all():
            raise RuntimeError("staged reference rejected the finite width fixture")
        fused_wmma[(1, 1)](a, w, sa, sw, out.view(torch.int16), n, k, m, n, True, num_warps=4)
        if span > 44:
            expected[0] = 0x7FC0
        if not torch.equal(expected, out.view(torch.int16)):
            raise RuntimeError(f"fused W4A4 width boundary failed at span {span}")
        values.append(int(out.view(torch.int16)[0, 0]) & 0xFFFF)
    return dict(spans=[0, 12, 13, 44, 45], first_output_words=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--storage-screen", action="store_true")
    parser.add_argument("--fused-screen", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    if args.fused_screen:
        print(json.dumps(dict(boundaries=fused_boundaries())), flush=True)
    idx = json.loads((args.checkpoint_root / "model.safetensors.index.json").read_bytes())["weight_map"]
    for key in KEYS:
        wn, sn = key + ".weight", key + ".weight_scale"
        with safe_open(args.checkpoint_root / idx[wn], framework="pt", device="cpu") as file:
            w = file.get_slice(wn)[:256].contiguous()
        with safe_open(args.checkpoint_root / idx[sn], framework="pt", device="cpu") as file:
            scales = file.get_slice(sn)[:256].contiguous()
        for m in (16, 64):
            generator = torch.Generator().manual_seed(8544)
            x = torch.randint(0, 256, (m, w.shape[1]), generator=generator, dtype=torch.uint8)
            xs = torch.randint(121, 129, (m, scales.shape[1]), generator=generator, dtype=torch.uint8)
            print(json.dumps(dict(weight=key, **panel(x, xs, w, scales, args.storage_screen, args.fused_screen))), flush=True)


if __name__ == "__main__":
    main()

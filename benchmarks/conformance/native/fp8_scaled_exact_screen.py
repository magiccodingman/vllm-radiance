"""Bounded native FP8 partial repair, exact stored scales, and one BF16 round."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_integer_decode import high_bit, merge
from bf16_integer_tiles import ms
from fp8_lattice_checkpoint_screen import COMPONENTS, check_reference


@triton.jit
def fp8_partials(a, w, out, n: tl.constexpr, k: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.program_id(1) * 16 + tl.arange(0, 16)
    group = tl.program_id(2)
    inner = group * 16 + tl.arange(0, 16)
    x = tl.load(a + row[:, None] * k + inner[None, :])
    y = tl.load(w + col[None, :] * k + inner[:, None])
    value = tl.dot(x, y, out_dtype=tl.float32)
    tl.store(out + (row[:, None] * n + col[None, :]) * (k // 16) + group, value)


@triton.jit
def fp8_integer(raw):
    code = raw.to(tl.int32)
    exp = (code >> 3) & 15
    mant = (code & 7) + tl.where(exp > 0, 8, 0)
    absolute = mant << tl.maximum(exp - 1, 0)
    return tl.where((code & 128) != 0, -absolute, absolute)


@triton.jit
def scale_significand(raw):
    exp = (raw >> 23) & 255
    fraction = raw & 0x7FFFFF
    return fraction | tl.where(exp != 0, 0x800000, 0), tl.maximum(exp, 1) - 150


@triton.jit
def checked_blocks(a, w, ascale, wscale, fp, dst, powers, uncertain,
                   n: tl.constexpr, k: tl.constexpr, hybrid: tl.constexpr):
    cell = tl.program_id(0)
    block = tl.program_id(1)
    row = cell // n
    col = cell % n
    g = tl.arange(0, 8)
    lane = tl.arange(0, 16)
    inner = block * 128 + g[:, None] * 16 + lane[None, :]
    aw = tl.load(a + row * k + inner)
    ww = tl.load(w + col * k + inner)
    x = fp8_integer(aw)
    y = fp8_integer(ww)
    ax = tl.abs(x)
    ay = tl.abs(y)
    ai = tl.load(ascale + row * (k // 128) + block)
    wi = tl.load(wscale + (col // 128) * (k // 128) + block)
    am, ap = scale_significand(ai)
    wm, wp = scale_significand(wi)
    # Admit the actual checkpoint's weight scale shape and compact width.
    # Only one of the scale significands may need the full binary32 width.
    low = wm & -wm
    strip = high_bit(low.to(tl.uint64))
    wm = wm >> strip
    wp += strip
    bad_code = tl.max(tl.max((((aw & 127) == 127) | ((ww & 127) == 127)).to(tl.int32), axis=1), axis=0)
    bad_scale = (ai <= 0) | (wi <= 0) | (((ai >> 23) & 255) == 255) | (((wi >> 23) & 255) == 255)
    reject = (bad_code != 0) | bad_scale | (wm > 255)
    if hybrid:
        lx = tl.min(tl.where(ax != 0, high_bit((ax & -ax).to(tl.uint64)), 0x7FFF), axis=1)
        ly = tl.min(tl.where(ay != 0, high_bit((ay & -ay).to(tl.uint64)), 0x7FFF), axis=1)
        # The normalized L1/Linf bound fits int64 before or after shifting.
        ax64 = ax.to(tl.int64)
        ay64 = ay.to(tl.int64)
        bound = tl.minimum(tl.sum(ax64, axis=1) * tl.max(ay64, axis=1),
                           tl.sum(ay64, axis=1) * tl.max(ax64, axis=1))
        admit = (bound >> tl.minimum(lx + ly, 63)) <= 2**24
        raw_partial = tl.load(fp + cell * (k // 16) + block * 8 + g)
        # Native float values are on the unscaled 2**-18 product lattice.
        native = (raw_partial * 262144.0).to(tl.int64)
        if tl.sum((~admit).to(tl.int32), axis=0) != 0:
            exact = tl.sum(tl.where(admit[:, None], 0, x.to(tl.int64) * y.to(tl.int64)), axis=1)
            subtotal = tl.sum(tl.where(admit, native, exact), axis=0)
        else:
            subtotal = tl.sum(native, axis=0)
        tl.store(uncertain + cell * (k // 128) + block, tl.sum((~admit).to(tl.int32), axis=0))
    else:
        subtotal = tl.sum(tl.sum(x.to(tl.int64) * y.to(tl.int64), axis=1), axis=0)
    multiplier = am.to(tl.uint64) * wm.to(tl.uint64)
    magnitude = tl.abs(subtotal).to(tl.uint64)
    mask = tl.full((), 0xFFFFFFFF, tl.uint64)
    # The multiplier is strictly below 2**32. Split the exact product at bit 32.
    bottom = (magnitude & mask) * multiplier
    upper = (magnitude >> 32) * multiplier + (bottom >> 32)
    polarity = tl.where(subtotal < 0, -1, 1).to(tl.int64)
    base = ap + wp - 18
    idx = cell * (k // 128 * 2) + block * 2
    tl.store(dst + idx, (bottom & mask).to(tl.int64) * polarity)
    tl.store(dst + idx + 1, upper.to(tl.int64) * polarity)
    tl.store(powers + idx, tl.where(reject, 32767, base))
    tl.store(powers + idx + 1, tl.where(reject, 32767, base + 32))


def screen(cpu_x, cpu_w, x_scales, w_scales):
    m, k = cpu_x.shape
    n = len(cpu_w)
    if m not in (16, 64) or n not in (16, 128) or k not in (512, 2048):
        raise ValueError("unqualified bounded screen shape")
    x, w = cpu_x.cuda(), cpu_w.cuda()
    xs, ws = x_scales.cuda().view(torch.int32), w_scales.cuda().view(torch.int32)
    partial = torch.empty((m, n, k // 16), dtype=torch.float32, device=x.device)
    subtotal = torch.empty((m, n, k // 64), dtype=torch.int64, device=x.device)
    powers = torch.empty_like(subtotal, dtype=torch.int16)
    uncertain = torch.empty((m, n, k // 128), dtype=torch.int32, device=x.device)
    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

    def run(hybrid):
        if hybrid:
            fp8_partials[(m // 16, n // 16, k // 16)](x, w, partial, n, k, num_warps=4)
        checked_blocks[(m * n, k // 128)](x.view(torch.uint8), w.view(torch.uint8), xs, ws,
                                         partial, subtotal, powers, uncertain, n, k, hybrid,
                                         num_warps=4)
        merge(subtotal, powers, output, wide=True)

    run(False)
    baseline = output.clone()
    run(True)
    if not torch.equal(output.view(torch.int16), baseline.view(torch.int16)):
        raise RuntimeError("native repaired output differs from full integer GPU reference")
    if not torch.isfinite(output).all():
        raise RuntimeError("unexpected rejection on positive fixtures")
    uncertainty_count = int(uncertain.sum())
    a_codes, w_codes = cpu_x.view(torch.uint8).tolist(), cpu_w.view(torch.uint8).tolist()
    rows = range(m) if m == 16 else (0, 1, m // 2, m - 1)
    cols = range(n) if n == 16 else (0, 1, n // 2, n - 1)
    output_words = output.view(torch.int16).cpu().tolist()
    for row, col in product(rows, cols):
        truth = check_reference(a_codes[row], w_codes[col], x_scales[row].tolist(),
                                w_scales[col // 128].tolist())
        if output_words[row][col] & 0xFFFF != truth:
            raise RuntimeError("native repaired output differs from independent rational reference")

    raw_x = x.view(torch.uint8)
    saved = xs[0].clone()
    first_code = raw_x[0, 0].clone()

    def check_reject():
        for hybrid in (False, True):
            run(hybrid)
            if not (output[0].view(torch.int16) == 0x7FC0).all():
                raise RuntimeError("invalid operand was accepted")
            if not torch.equal(output[1:].view(torch.int16), baseline[1:].view(torch.int16)):
                raise RuntimeError("invalid operand affected another row")

    xs[0, 0] = -1
    check_reject()
    xs[0].copy_(saved)
    raw_x[0, 0] = 127
    check_reject()
    raw_x[0, 0].copy_(first_code)
    # Mix min subnormal and max finite scale in separate nonzero blocks.
    xs[0, 0] = 1
    xs[0, 1] = 0x7F7FFFFF
    check_reject()
    xs[0].copy_(saved)

    def capture(hybrid):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(hybrid)
        graph.replay()
        if not torch.equal(output.view(torch.int16), baseline.view(torch.int16)):
            raise RuntimeError("restored input failed graph parity")
        return graph

    integer_graph, hybrid_graph = capture(False), capture(True)
    xs[0, 0] = -1
    hybrid_graph.replay()
    if not (output[0].view(torch.int16) == 0x7FC0).all():
        raise RuntimeError("graph replay reused an old scale")
    xs[0].copy_(saved)
    hybrid_graph.replay()
    if not torch.equal(output.view(torch.int16), baseline.view(torch.int16)):
        raise RuntimeError("graph failed to restore baseline")
    return dict(m=m, n=n, k=k, oracle_checks=len(rows)*len(cols), compared_words=m*n,
                uncertain=uncertainty_count, full_integer_ms=ms(lambda: run(False)),
                hybrid_ms=ms(lambda: run(True)), integer_graph_ms=ms(integer_graph.replay),
                hybrid_graph_ms=ms(hybrid_graph.replay), explicit_partial_bytes=partial.numel()*4,
                negative_controls=["invalid_scale", "nonfinite_code", "merge_width", "graph_invalid_scale"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    idx = json.loads((args.checkpoint_root / "model.safetensors.index.json").read_bytes())["weight_map"]
    m, n = (64, 128) if args.expanded else (16, 16)
    for key in (COMPONENTS[0], COMPONENTS[-1]):
        wn, sn = key + ".weight", key + ".weight_scale_inv"
        with safe_open(args.checkpoint_root / idx[wn], framework="pt", device="cpu") as file:
            view = file.get_slice(wn)
            k = view.get_shape()[1] if args.expanded else 512
            w = view[:n, :k].contiguous()
        with safe_open(args.checkpoint_root / idx[sn], framework="pt", device="cpu") as file:
            scales = file.get_slice(sn)[:1, :k // 128].contiguous()
        x = torch.randn((m, k // 128, 128), generator=torch.Generator().manual_seed(7605))
        activation_scales = x.abs().amax(dim=-1) / 448
        quant = (x / activation_scales[:, :, None]).flatten(1).to(torch.float8_e4m3fn)
        print(json.dumps(dict(weight=key, **screen(quant, w, activation_scales, scales))), flush=True)


if __name__ == "__main__":
    main()

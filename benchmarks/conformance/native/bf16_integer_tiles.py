"""Offline gfx1201 exact-integer tile feasibility, with a host exact merge."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16, round_scaled_bf16


@triton.jit
def integer_tiles(x, w, partial, exponent, k: tl.constexpr, n: tl.constexpr,
                  outputs: tl.constexpr, chunk: tl.constexpr, pairs: tl.constexpr,
                  max_shift: tl.constexpr, exact_bound: tl.constexpr, wide: tl.constexpr):
    pair = tl.program_id(0) * pairs + tl.arange(0, pairs)
    tile = tl.program_id(1)
    pos = tile * chunk + tl.arange(0, chunk)
    a = tl.load(x + (pair // n)[:, None] * k + pos[None, :], pair[:, None] < outputs, 0)
    b = tl.load(w + (pair % n)[:, None] * k + pos[None, :], pair[:, None] < outputs, 0)

    a_exp = (a.to(tl.int32) >> 7) & 255
    b_exp = (b.to(tl.int32) >> 7) & 255
    a_sig = (a.to(tl.int32) & 127) + tl.where(a_exp != 0, 128, 0)
    b_sig = (b.to(tl.int32) & 127) + tl.where(b_exp != 0, 128, 0)
    magnitude = a_sig * b_sig
    power = tl.maximum(a_exp, 1) + tl.maximum(b_exp, 1) - 268
    base = tl.min(tl.where(magnitude != 0, power, 256), axis=1)
    top = tl.max(tl.where(magnitude != 0, power, -512), axis=1)
    nonfinite = tl.max(((a_exp == 255) | (b_exp == 255)).to(tl.int32), axis=1)
    span = top - base
    within_range = span <= max_shift
    if exact_bound:
        shift_limit: tl.constexpr = 47
        if tl.max((~within_range).to(tl.int32), axis=0) != 0:
            shifts = tl.minimum(tl.maximum(power - base[:, None], 0), shift_limit)
            absolute = magnitude.to(tl.uint64) << shifts
            mask = tl.full((), 0xFFFFFFFF, tl.uint64)
            low = tl.sum(absolute & mask, axis=1)
            high = tl.sum(absolute >> 32, axis=1) + (low >> 32)
            within_range = (span <= shift_limit) & (high < (1 << 31))
    else:
        shift_limit: tl.constexpr = max_shift
    valid = (nonfinite == 0) & within_range

    shift = tl.minimum(tl.maximum(power - base[:, None], 0), shift_limit)
    signed = tl.where((a ^ b) < 0, -magnitude, magnitude).to(tl.int64)
    if wide:
        upper = tl.full((pairs,), 0, tl.int64)
        if tl.max((~within_range).to(tl.int32), axis=0) != 0:
            width = tl.minimum(tl.maximum(power - base[:, None], 0), 63)
            low = (signed.to(tl.uint64) << width) & tl.full((), 0xFFFFFFFF, tl.uint64)
            high = tl.where(width <= 32, signed >> ((32 - width) & 63), signed << ((width - 32) & 63))
            low_sum = tl.sum(low, axis=1)
            subtotal = (low_sum & tl.full((), 0xFFFFFFFF, tl.uint64)).to(tl.int64)
            upper = tl.sum(high, axis=1) + (low_sum >> 32).to(tl.int64)
            valid = (nonfinite == 0) & (span <= 63)
        else:
            subtotal = tl.sum(signed << shift, axis=1)
        offset = pair * (2 * (k // chunk)) + tile * 2
        tl.store(partial + offset + 1, upper, pair < outputs)
        tl.store(exponent + offset + 1, tl.minimum(base, 242) + 32, pair < outputs)
    else:
        subtotal = tl.sum(tl.where(valid[:, None], signed << shift, 0), axis=1)
        offset = pair * (k // chunk) + tile
    tl.store(partial + offset, subtotal, pair < outputs)
    tl.store(exponent + offset, tl.where(valid, tl.minimum(base, 242), 32767), pair < outputs)


def launch(x, w, partial, exponent, chunk, *, exact_bound=False, wide=False):
    m, k = x.shape
    n = len(w)
    max_shift = 63 - 16 - (chunk - 1).bit_length()
    integer_tiles[(triton.cdiv(m * n, 4), k // chunk)](
        x.view(torch.int16), w.view(torch.int16), partial, exponent,
        k, n, m * n, chunk, 4, max_shift, exact_bound, wide, num_warps=4,
    )


def allocations(m, n, k, chunk, *, wide=False):
    if chunk not in (32, 64, 128, 256) or k % chunk:
        raise ValueError("unsupported tile geometry")
    count = (k // chunk) * (2 if wide else 1)
    shape = (m, n, count)
    if m * n * count * 10 > 512 * 1024**2:
        raise ValueError("partial workspace exceeds 512 MiB")
    return (torch.empty(shape, device="cuda", dtype=torch.int64),
            torch.empty(shape, device="cuda", dtype=torch.int16))


def merge_row(partial, exponents):
    output = []
    for sums, scales in zip(partial, exponents, strict=True):
        if 32767 in scales:
            output.append(None)
        else:
            base = min(scales)
            total = sum(value << (power - base) for value, power in zip(sums, scales, strict=True))
            output.append(round_scaled_bf16(total, base))
    return output


def ms(operation):
    for _ in range(3):
        operation()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(3):
            operation()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 3)
    return sorted(samples)


def panel(weight_cpu):
    weights = weight_cpu.cuda()
    n, k = weights.shape
    rng = torch.Generator().manual_seed(1847)
    focal = torch.randn(k, generator=rng).bfloat16()
    held = torch.randn(k, generator=rng).bfloat16()
    checkpoint_words = words(weight_cpu)
    focal_words = words(focal)
    expected = [exact_dot_bf16(focal_words, column) for column in checkpoint_words]
    measurements = []
    for chunk in (64, 128):
        for m in (1, 8, 128, 1418):
            x = torch.randn((m, k), generator=rng).to(device="cuda", dtype=torch.bfloat16)
            torch_focal, torch_held = focal.cuda(), held.cuda()
            partial, exponent = allocations(m, n, k, chunk)
            stock = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

            def integer():
                launch(x, weights, partial, exponent, chunk)

            integer()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                integer()
            positions = sorted({0, m // 2, m - 1})
            rows = []
            for pos in positions:
                x[pos].copy_(torch_focal)
                graph.replay()
                graph_result = merge_row(partial[pos].tolist(), exponent[pos].tolist())
                integer()
                eager = merge_row(partial[pos].tolist(), exponent[pos].tolist())
                x[pos].copy_(torch_held)
                graph.replay()
                changed = merge_row(partial[pos].tolist(), exponent[pos].tolist())
                rows.append({
                    "position": pos, "overflow_cells": eager.count(None),
                    "exact_disagreements": sum(a is not None and a != b for a, b in zip(eager, expected, strict=True)),
                    "graph_disagreements": sum(a != b for a, b in zip(graph_result, eager, strict=True)),
                    "change_observed": changed != eager,
                })
            measurements.append({
                "rows": m, "chunk": chunk, "focals": rows,
                "partial_bytes": m * n * (k // chunk) * 10,
                "range_rejected_tiles": int((exponent == 32767).sum().item()),
                "integer_partial_ms": ms(integer),
                "stock_full_ms": ms(lambda: torch.mm(x, weights.T, out=stock)),
            })
    return measurements


def controls():
    x = torch.zeros((7, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((1, 128), device="cuda", dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([2**30, 1, -(2**30)], device="cuda", dtype=torch.bfloat16)
    x[1, :3] = torch.tensor([2**80, 1, -(2**80)], device="cuda", dtype=torch.bfloat16)
    x[2, 0] = float("nan")
    x[3, [64, 0, 65]] = x[1, :3]
    x[4, 0] = 2**-133
    x[5, :2] = torch.tensor([1, 2**-8], device="cuda", dtype=torch.bfloat16)
    x[6, :2] = torch.finfo(torch.bfloat16).max
    partial, exponent = allocations(7, 1, 128, 64)
    launch(x, w, partial, exponent, 64)
    results = [merge_row(a, b)[0] for a, b in zip(partial.tolist(), exponent.tolist(), strict=True)]
    expected = [0x3F80, None, None, 0x3F80, 0x0001, 0x3F80, 0x7F80]
    if results != expected:
        raise AssertionError(f"unexpected cancellation and range controls {results}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    keys = ("4.attn_hyper_connection.input_mix_weight_down.weight", "3.mlp.shared_expert.gate_proj.weight")
    payload = {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "controls": controls(), "panels": {}}
    for key in keys:
        name = "model.language_model.layers." + key
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            w = shard.get_slice(name)[:256, :].contiguous()
        if w.dtype != torch.bfloat16 or w.shape[1] not in (2048, 8192):
            raise ValueError("unsupported checkpoint descriptor")
        payload["panels"][name] = {
            "shape": list(w.shape), "sha256": hashlib.sha256(w.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "comparisons": panel(w),
        }
    print(json.dumps(payload, indent=2))
    if any(f["exact_disagreements"] or f["graph_disagreements"] or not f["change_observed"]
           for panel_ in payload["panels"].values() for run in panel_["comparisons"] for f in run["focals"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

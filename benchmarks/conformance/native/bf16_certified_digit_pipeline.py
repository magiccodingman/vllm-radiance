"""End-to-end, fail-closed bounded integer certificate experiment on gfx1201."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_digit_center import digit_center, gpu_dot
from bf16_digit_epilogue import certify, interval_words
from bf16_dual_wmma_prefill import launch as launch_wmma
from bf16_fused_exact_prefill import exact_cell, run_fused
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@triton.jit
def pack_rows(source, digits, metadata, rows: tl.constexpr, k: tl.constexpr, low_stats=None):
    row = tl.program_id(0)
    pos = row * k + tl.arange(0, k)
    raw = tl.load(source + pos).to(tl.int32)
    exp = (raw >> 7) & 255
    mant = (raw & 127) + tl.where(exp != 0, 128, 0)
    peak = tl.max(exp, axis=0)
    scale = tl.maximum(peak, 1) - 147
    shift = tl.maximum(exp, 1) - 134 - scale
    right = tl.minimum(tl.maximum(-shift, 0), 16)
    left = tl.minimum(tl.maximum(shift, 0), 13)
    coarse = tl.where(shift >= 0, mant << left, mant >> right)
    remainder = mant & ((1 << right) - 1)
    # When the shift is at least 16 every nonzero residual is <1 fine unit.
    tail = ((remainder << 8) + (1 << right) - 1) >> right
    sign = tl.where(raw < 0, -1, 1)
    low_digit = coarse & 127
    tl.store(digits + pos, low_digit * sign)
    if low_stats is not None:
        tl.store(low_stats + row * 2, tl.sum(low_digit, axis=0))
        tl.store(low_stats + row * 2 + 1, tl.max(low_digit, axis=0))
    tl.store(digits + rows * k + pos, ((coarse >> 7) & 127) * sign)
    tl.store(digits + 2 * rows * k + pos, (coarse >> 14) * sign)
    entry = row * 6
    tl.store(metadata + entry, scale)
    # K2048 times a 21-bit unsigned coefficient fits uint32, not int32.
    coarse_l1 = tl.sum(coarse.to(tl.uint32), axis=0)
    tl.store(metadata + entry + 1, coarse_l1.to(tl.int32))
    tl.store(metadata + entry + 2, tl.max(coarse, axis=0))
    tl.store(metadata + entry + 3, tl.sum(tail, axis=0))
    tl.store(metadata + entry + 4, tl.max(tail, axis=0))
    tl.store(metadata + entry + 5, peak != 255)


@triton.jit
def eval_certificate(center, am, bm, y, indices, count, n: tl.constexpr,
                     cells: tl.constexpr, capacity: tl.constexpr, block: tl.constexpr,
                     extra_coarse_radius: tl.constexpr, low_a=None, low_b=None,
                     compact_center: tl.constexpr = False, shift_stats=None, other_center=None):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    mask = pos < cells
    value = tl.load(center + pos, mask, 0)
    if other_center is not None:
        tl.static_assert(not compact_center)
        value = value + tl.load(other_center + pos, mask, 0)
    if compact_center:
        if shift_stats is None:
            shift = 22
            radius = 1 << 21
        else:
            tile = (pos // n // 32) * (n // 64) + (pos % n // 64)
            shift = tl.load(shift_stats + tile, mask, 0).to(tl.int32)
            radius = tl.where(shift > 0, 1 << tl.maximum(shift - 1, 0), 0)
        value = (value.to(tl.int64) << shift) + radius
    elif low_a is not None:
        ai = (pos // n) * 2
        bi = (pos % n) * 2
        a1 = tl.load(low_a + ai, mask, 0)
        amax = tl.load(low_a + ai + 1, mask, 0)
        b1 = tl.load(low_b + bi, mask, 0)
        bmax = tl.load(low_b + bi + 1, mask, 0)
        radius = tl.minimum(a1 * bmax, amax * b1).to(tl.int64)
    else:
        radius = extra_coarse_radius
    certify(value, am, bm, y, indices, count, pos, mask, n, capacity, radius)


@triton.jit
def eval_certificate_rect(center, am, bm, y, indices, count, m: tl.constexpr,
                          n: tl.constexpr, capacity: tl.constexpr,
                          block_m: tl.constexpr, block_n: tl.constexpr):
    row = tl.program_id(0) * block_m + tl.arange(0, block_m)
    col = tl.program_id(1) * block_n + tl.arange(0, block_n)
    r = tl.reshape(tl.broadcast_to(row[:, None], (block_m, block_n)), (block_m * block_n,))
    c = tl.reshape(tl.broadcast_to(col[None, :], (block_m, block_n)), (block_m * block_n,))
    pos = r * n + c
    mask = (r < m) & (c < n)
    value = tl.load(center + pos, mask, 0)
    certify(value, am, bm, y, indices, count, pos, mask, n, capacity, row=r, column=c)


@triton.jit
def sparse_exact(x, w, y, indices, count, n: tl.constexpr, k: tl.constexpr, capacity: tl.constexpr,
                 narrow_first: tl.constexpr = False, extended: tl.constexpr = False):
    requested = tl.load(count)
    if requested <= capacity:
        for i in range(tl.program_id(0), requested, tl.num_programs(0)):
            cell = tl.load(indices + i)
            tl.store(y + cell, exact_cell(x, w, cell, n, k, narrow_first, extended))


@triton.jit
def sparse_center_correction(x, w, ad, wd, am, wm, center, y, indices, count, residual,
                             n: tl.constexpr, k: tl.constexpr, capacity: tl.constexpr,
                             collect_stats: tl.constexpr, extended: tl.constexpr = False):
    requested = tl.load(count)
    if requested <= capacity:
        lane = tl.arange(0, k)
        local_residual = tl.full((), 0, tl.int32)
        for i in range(tl.program_id(0), requested, tl.num_programs(0)):
            cell = tl.load(indices + i)
            row = cell // n
            col = cell % n
            ax = tl.load(ad + row * k + lane).to(tl.int32)
            bw = tl.load(wd + col * k + lane).to(tl.int32)
            correction = tl.sum(ax * bw, axis=0)
            restored = tl.load(center + cell) + correction.to(tl.int64)
            word, same, valid = interval_words(restored, am, wm, cell, True, n, row=row, column=col)
            if valid & ~same:
                word = exact_cell(x, w, cell, n, k, True, extended)
                local_residual += 1
            tl.store(y + cell, tl.where(valid, word, 0x7FC0))
        if collect_stats:
            tl.store(residual + tl.program_id(0), local_residual)


def pack_alloc(m, k, device):
    return (torch.empty((3, m, k), dtype=torch.int8, device=device),
            torch.empty((m, 6), dtype=torch.int32, device=device))


def run_pack(source, digits, metadata, low_stats=None):
    m, k = source.shape
    pack_rows[(m,)](source.view(torch.int16), digits, metadata, m, k, low_stats, num_warps=4)


class Pipeline:
    """K2048 only. No dynamic allocation, and unresolved cells retain a rejection word."""

    def __init__(self, x, weight, *, fallback_capacity=None, fused=False, rows=None, low_stats=False, compact=False):
        self.x, self.weight = x, weight
        n, kw = weight.shape
        if x is None:
            m, k = rows, kw
        else:
            m, k = x.shape
        if type(m) is not int or k != 2048 or kw != k or n % 64 or not (1 <= m <= 1424 and 64 <= n <= 6144):
            raise ValueError("unqualified pipeline geometry")
        device = weight.device
        if (weight.dtype != torch.bfloat16 or not weight.is_contiguous() or
                (x is not None and (x.dtype != weight.dtype or x.device != device or not x.is_contiguous()))):
            raise ValueError("expected contiguous BF16 on one device")
        if compact and (fused or low_stats):
            raise ValueError("compact center uses the complete staged certificate")
        self.m, self.n, self.k = m, n, k
        self.capacity = fallback_capacity if fallback_capacity is not None else min(m * n, max(32, triton.cdiv(m * n, 16)))
        if not 1 <= self.capacity <= m * n:
            raise ValueError("invalid fallback capacity")
        self.digits, self.meta = pack_alloc(m, k, device)
        self.weight_digits, self.weight_meta = pack_alloc(n, k, device)
        self.fused = fused
        self.center = None if fused else torch.empty(
            (m, n), device=device, dtype=torch.int32 if compact else torch.int64
        )
        self.center_shifts = torch.empty(
            (triton.cdiv(m, 32), n // 64), device=device, dtype=torch.uint8
        ) if compact else None
        self.output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
        self.indices = torch.empty(self.capacity, device=device, dtype=torch.int32)
        self.count = torch.zeros((), device=device, dtype=torch.int32)
        self.low_a = torch.empty((m, 2), device=device, dtype=torch.int32) if low_stats else None
        self.low_b = torch.empty((n, 2), device=device, dtype=torch.int32) if low_stats else None
        self.pack_weights(weight)

    def pack_weights(self, weight):
        if (weight.shape != (self.n, self.k) or weight.device != self.weight.device
                or weight.dtype != self.weight.dtype or not weight.is_contiguous()):
            raise ValueError("weight does not match the allocated pipeline")
        run_pack(weight, self.weight_digits, self.weight_meta, self.low_b)
        self.weight = weight

    def packing(self, inputs=None):
        run_pack(self.x if inputs is None else inputs, self.digits, self.meta, self.low_a)

    def product(self, *, block_k=32, omit_low_product=False):
        return gpu_dot(self.digits, self.weight_digits, self.center, (32, 64),
                block_k=block_k, omit_low_product=omit_low_product,
                compact_center=self.center_shifts is not None, shift_stats=self.center_shifts)

    def certification(self, *, extra_coarse_radius=0, low_a=None, low_b=None):
        if self.center_shifts is not None and (extra_coarse_radius or low_a is not None or low_b is not None):
            raise ValueError("compact certificate requires its recorded tile shifts")
        self.count.zero_()
        eval_certificate[(triton.cdiv(self.m * self.n, 128),)](
            self.center, self.meta, self.weight_meta, self.output.view(torch.int16),
            self.indices, self.count, self.n, self.m * self.n, self.capacity, 128, extra_coarse_radius, low_a, low_b,
            compact_center=self.center_shifts is not None, shift_stats=self.center_shifts, num_warps=4,
        )

    def certification_rect(self, tile):
        if self.center_shifts is not None:
            raise ValueError("rectangular certificate does not read compact tile shifts")
        self.count.zero_()
        block_m, block_n = tile
        grid = (triton.cdiv(self.m, block_m), triton.cdiv(self.n, block_n))
        eval_certificate_rect[grid](
            self.center, self.meta, self.weight_meta, self.output.view(torch.int16),
            self.indices, self.count, self.m, self.n, self.capacity, block_m, block_n,
            num_warps=4,
        )

    def fused_product(self):
        self.count.zero_()
        digit_center[(triton.cdiv(self.m, 32), self.n // 64)](
            self.digits, self.weight_digits, self.output.view(torch.int16),
            self.m, self.n, self.k, 32, 64, 32,
            am=self.meta, bm_meta=self.weight_meta, indices=self.indices,
            count=self.count, capacity=self.capacity, fuse=True,
            num_warps=4, num_stages=1,
        )

    def fallback(self, *, narrow_first=False, max_programs=512, extended=False, inputs=None):
        if not 1 <= max_programs <= 4096:
            raise ValueError("invalid research fallback grid")
        sparse_exact[(min(max_programs, self.capacity),)](
            (self.x if inputs is None else inputs).view(torch.int16), self.weight.view(torch.int16),
            self.output.view(torch.int16), self.indices, self.count, self.n, self.k, self.capacity,
            narrow_first, extended, num_warps=4,
        )

    def correct_sparse_center(self, residual=None, *, collect_stats=False, extended=False, inputs=None):
        if self.center_shifts is not None:
            raise ValueError("sparse ninth-product repair requires a full-width center")
        if collect_stats and (residual is None or residual.numel() < min(512, self.capacity)):
            raise ValueError("missing storage for sparse correction counters")
        programs = min(512, self.capacity)
        sparse_center_correction[(programs,)](
            (self.x if inputs is None else inputs).view(torch.int16), self.weight.view(torch.int16), self.digits, self.weight_digits,
            self.meta, self.weight_meta, self.center, self.output.view(torch.int16), self.indices,
            self.count, residual, self.n, self.k, self.capacity, collect_stats, extended, num_warps=4,
        )

    def run(self):
        self.packing()
        if self.fused:
            self.fused_product()
        else:
            self.product()
            self.certification()
        self.fallback()

    def explicit_bytes(self):
        return sum(a.numel() * a.element_size() for a in (
            self.digits, self.meta, self.weight_digits, self.weight_meta,
            self.center, self.center_shifts, self.output, self.indices, self.count, self.low_a, self.low_b,
        ) if a is not None)


def controls(fused):
    x = torch.zeros((7, 2048), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((64, 2048), device="cuda", dtype=torch.bfloat16)
    w[:, :3] = 1
    x[0, :3] = torch.tensor([2**30, 1, -(2**30)], device="cuda", dtype=x.dtype)
    x[1, :2] = torch.tensor([1, 2**-8], device="cuda", dtype=x.dtype)
    x[2, :2] = torch.tensor([1, 3 * 2**-8], device="cuda", dtype=x.dtype)
    x[3, 0] = 2**-133
    w[0, 0] = 0.5
    x[4, 0] = float("nan")
    x[5, :3] = torch.tensor([2**80, 1, -(2**80)], device="cuda", dtype=x.dtype)
    x[6, 0] = -(2**-133)
    plan = Pipeline(x, w, fallback_capacity=x.shape[0] * w.shape[0], fused=fused)
    plan.run()
    actual = words(plan.output)
    for i in range(len(x)):
        for j in (0, 1, 63):
            if i == 4 or (i == 5 and j != 0):
                expected = 0x7FC0
            else:
                expected = exact_dot_bf16(words(x[i:i + 1])[0], words(w[j:j + 1])[0])
            if actual[i][j] != expected:
                raise AssertionError(f"incorrect exceptional control {i},{j}: {actual[i][j]:04x}, {expected:04x}")
    limited = Pipeline(x, w, fallback_capacity=1, fused=fused)
    limited.run()
    if int(limited.count) <= limited.capacity or set(words(limited.output[0:1])[0][1:]) != {0x7FC0}:
        raise AssertionError("overflow did not fail closed")
    return {"fallback_count": int(plan.count), "overflow_requests": int(limited.count), "first_column": [row[0] for row in actual],
            "ordinary_column": [row[1] for row in actual]}


def same_bits(left, right):
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


def offset_clone(source):
    backing = torch.empty(source.numel() + 1, device=source.device, dtype=source.dtype)
    result = backing[1:].view(source.shape)
    result.copy_(source)
    return result


def panel(cpu_weight, fused, holdout, fallback_divisor):
    n, k = cpu_weight.shape
    w = cpu_weight.cuda()
    rng = torch.Generator().manual_seed(91633 if holdout else 4107)
    cols = (0, 1, n // 2, n - 1)
    truth_weights = {j: words(cpu_weight[j:j + 1])[0] for j in cols}
    reports = []
    for m in (1, 2, 4, 8, 32, 128, 256, 512, 1424):
        cpu = torch.randn((m, k), generator=rng).bfloat16()
        cpu[0, 1::2] *= 2**-9
        x = cpu.cuda()
        capacity = min(m * n, max(32, triton.cdiv(m * n, fallback_divisor)))
        plan = Pipeline(x, w, fused=fused, fallback_capacity=capacity)
        stock_out = torch.empty_like(plan.output)

        def stock():
            torch.mm(x, w.T, out=stock_out)

        plan.run()
        report = {"m": m, "n": n, "k": k, "fallback_requested": int(plan.count),
                  "fallback_capacity": plan.capacity, "rejected": int((plan.output.view(torch.int16) == 0x7FC0).sum()),
                  "explicit_bytes": plan.explicit_bytes()}
        count = 0
        for i in sorted({0, m // 2, m - 1}):
            row = words(cpu[i:i + 1])[0]
            actual = words(plan.output[i:i + 1])[0]
            for j in cols:
                expected = exact_dot_bf16(row, truth_weights[j])
                if actual[j] != expected:
                    raise AssertionError(f"pipeline mismatch M{m} at {i},{j}")
                count += 1
        if report["rejected"]:
            raise AssertionError(f"unresolved cells on the ordinary workload: {report}")
        frozen = plan.output.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run()
        x.copy_(cpu.flip(0))
        graph.replay()
        if not same_bits(plan.output.flip(0), frozen):
            raise AssertionError("row reversal changed certified output")
        x.copy_(cpu)
        graph.replay()
        if not same_bits(plan.output, frozen):
            raise AssertionError("graph restore changed certified output")
        if m == 128:
            offset = Pipeline(offset_clone(x), offset_clone(w), fused=fused, fallback_capacity=capacity)
            offset.run()
            if not same_bits(offset.output, frozen):
                raise AssertionError("contiguous storage offset changed certified output")
            report["offset_agreement_words"] = frozen.numel()
            peer = torch.randn((m, k), generator=rng).bfloat16()
            peer[0].copy_(cpu[0])
            x.copy_(peer)
            graph.replay()
            if not same_bits(plan.output[0], frozen[0]):
                raise AssertionError("independent peers changed certified output")
            report["changed_peer_agreement_words"] = n
            x.copy_(cpu)
            plan.run()
        report["oracle_checks"] = count
        stages = [("activation_pack", plan.packing)]
        if fused:
            stages.append(("center_and_certificate", plan.fused_product))
        else:
            stages.extend([("integer_center", plan.product), ("certificate_and_compaction", plan.certification)])
        stages.extend([("fallback", plan.fallback), ("complete", plan.run),
                       ("complete_graph", graph.replay), ("stock", stock)])
        report["stage_ms"] = {name: ms(method) for name, method in stages}
        if m == 1424 and fused:
            staged = Pipeline(x, w, fallback_capacity=capacity)
            staged.run()
            if int(staged.count) != int(plan.count) or not same_bits(staged.output, frozen):
                raise AssertionError("fused and staged certification disagree")
            report["full_staged_agreement_words"] = frozen.numel()
            report["stage_ms"]["staged_complete"] = ms(staged.run)
            report["staged_explicit_bytes"] = staged.explicit_bytes()
        if m == 1424:
            prior_out = torch.empty_like(plan.output)

            def prior_exact():
                run_fused(x, w, prior_out)

            prior_exact()
            if not same_bits(prior_out, frozen):
                raise AssertionError("full matrix differs from prior exact implementation")
            report["full_prior_exact_agreement_words"] = prior_out.numel()
            report["stage_ms"]["prior_exact"] = ms(prior_exact)
            report["stage_ms"]["group_two"] = ms(lambda: launch_wmma("group2", x, w, prior_out, 64))
        reports.append(report)
    return reports


def load_checkpoint_weights(root, family, holdout=False):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = {
        "gdn": ("4.linear_attn.in_proj_qkv.weight", "4.linear_attn.in_proj_z.weight"),
        "main": ("3.self_attn.q_proj.weight", "3.self_attn.k_proj.weight", "3.self_attn.v_proj.weight"),
    }
    shards = []
    for name in names[family]:
        if holdout and family == "gdn":
            name = name.replace("4.linear_attn", "5.linear_attn")
        key = "model.language_model.layers." + name
        with safe_open(root / index[key], framework="pt", device="cpu") as shard:
            view = shard.get_slice(key)
            half = view.get_shape()[0] // 2
            shards.append((view[half:] if holdout else view[:half]).contiguous())
    return torch.cat(shards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--fallback-divisor", type=int, choices=(8, 16), default=16)
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    print(json.dumps({"family": args.family, "weight_sha256": fingerprint(weights),
                      "fused": args.fused, "holdout": args.holdout, "controls": controls(args.fused),
                      "fallback_divisor": args.fallback_divisor,
                      "measurements": panel(weights, args.fused, args.holdout, args.fallback_divisor)}, indent=2))


if __name__ == "__main__":
    main()

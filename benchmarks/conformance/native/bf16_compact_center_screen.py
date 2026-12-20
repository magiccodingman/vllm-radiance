"""Screen half-width BF16 certificate centers with exact sparse repair."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton

from bf16_certified_digit_pipeline import Pipeline, eval_certificate, load_checkpoint_weights, same_bits
from bf16_digit_center import gpu_dot
from bf16_fused_exact_prefill import run_fused
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def panel(weights, rows):
    n, k = weights.shape
    rng = torch.Generator().manual_seed(5120)
    x = torch.randn((rows, k), generator=rng, dtype=torch.bfloat16).cuda()
    p = Pipeline(x, weights, fallback_capacity=rows*n // 8)
    exact = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    run_fused(x, weights, exact)
    if not torch.isfinite(exact).all():
        raise RuntimeError("independent exact control rejected ordinary input")
    compact = torch.empty((rows, n), device=x.device, dtype=torch.int32)

    shifts = torch.empty((triton.cdiv(rows, 32), n // 64), dtype=torch.uint8, device=x.device)

    def run(route):
        use_compact = route != "control"
        stats = shifts if route == "adaptive" else None
        center = compact if use_compact else p.center
        p.packing()
        gpu_dot(p.digits, p.weight_digits, center, (32, 64), block_k=128, compact_center=use_compact, shift_stats=stats)
        p.count.zero_()
        eval_certificate[(triton.cdiv(rows*n, 128),)](
            center, p.meta, p.weight_meta, p.output.view(torch.int16), p.indices, p.count,
            n, rows*n, p.capacity, 128, 0, compact_center=use_compact, shift_stats=stats, num_warps=4,
        )
        p.fallback(narrow_first=True)

    routes = {}
    for route in ("control", "fixed", "adaptive"):
        run(route)
        if not same_bits(exact, p.output):
            raise RuntimeError(f"center storage changed a final word, route={route}")
        if route == "adaptive":
            expanded = shifts.repeat_interleave(32, dim=0)[:rows].repeat_interleave(64, dim=1)
            expected = (p.center >> expanded).to(torch.int32)
        else:
            expected = (p.center >> 22).to(torch.int32)
        if route != "control" and not torch.equal(expected, compact):
            raise RuntimeError("compact center does not preserve the signed floor")
        routes[route] = dict(queued=int(p.count))
        if route == "adaptive":
            routes[route]["min_shift"] = int(shifts.min())
            routes[route]["max_shift"] = int(shifts.max())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(route)
        x[0].neg_()
        graph.replay()
        if same_bits(exact[0], p.output[0]):
            raise RuntimeError("compacted center graph did not see input change")
        x[0].neg_()
        graph.replay()
        if not same_bits(exact, p.output):
            raise RuntimeError("restored graph changed a final BF16 word")
        routes[route]["graph_ms"] = ms(graph.replay)

    paired = []
    orders = (("control", "fixed", "adaptive"), ("adaptive", "fixed", "control"),
              ("fixed", "control", "adaptive"), ("adaptive", "control", "fixed"))
    for order in orders:
        paired.append({route: ms(lambda: run(route)) for route in order})
    return dict(m=rows, n=n, k=k, compared_words=rows*n, saved_center_bytes=rows*n*4,
                shift_metadata_bytes=shifts.numel(), routes=routes, paired=paired)


def extrema_control():
    x = torch.full((2, 2048), 255/128, device="cuda", dtype=torch.bfloat16)
    x[1].neg_()
    w = torch.full((64, 2048), 255/128, device=x.device, dtype=x.dtype)
    p = Pipeline(x, w, fallback_capacity=128)
    compact = torch.empty((p.m, p.n), dtype=torch.int32, device=x.device)
    shifts = torch.empty((1, 1), dtype=torch.uint8, device=x.device)
    p.packing()
    p.product(block_k=128)
    expected_center = (255 << 13)**2 * 2048
    if p.center[:, 0].tolist() != [expected_center, -expected_center]:
        raise RuntimeError("reference extremal center is not exact")
    truth = [exact_dot_bf16(row, words(w[:1])[0]) for row in words(x)]
    for meta in (None, shifts):
        gpu_dot(p.digits, p.weight_digits, compact, (32, 64), block_k=128,
                compact_center=True, shift_stats=meta)
        if not torch.equal((p.center >> 22).to(torch.int32), compact):
            raise RuntimeError("extremal signed compact storage overflow")
        if meta is not None and int(shifts) != 22:
            raise RuntimeError("adaptive exponent missed the extremal range")
        p.count.zero_()
        eval_certificate[(1,)](compact, p.meta, p.weight_meta, p.output.view(torch.int16),
                              p.indices, p.count, p.n, p.m*p.n, p.capacity, 128, 0,
                              compact_center=True, shift_stats=meta, num_warps=4)
        p.fallback(narrow_first=True)
        if words(p.output) != [[ref]*p.n for ref in truth]:
            raise RuntimeError("extremal compact arithmetic differs from independent oracle")
    return dict(center=expected_center, positive_and_negative=truth, shift=int(shifts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--bounds-only", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    if args.bounds_only:
        print(json.dumps(extrema_control()))
        return
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    print(json.dumps(dict(family=args.family, holdout=args.holdout, weight_sha256=fingerprint(weights))), flush=True)
    w = weights.cuda()
    for m in (8, 512, 1424):
        print(json.dumps(panel(w, m)), flush=True)


if __name__ == "__main__":
    main()

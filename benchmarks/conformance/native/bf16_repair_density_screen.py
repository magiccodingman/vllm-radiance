"""Measure repair demand from packing statistics, with a sign-only counterexample."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import Pipeline, load_checkpoint_weights, run_pack
from bf16_digit_center import gpu_dot
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def counts_by_row(p):
    requested = int(p.count)
    if requested > p.capacity:
        raise RuntimeError("census exceeded its separately bounded list capacity")
    rows = p.indices[:requested].to(torch.int64) // p.n
    return torch.bincount(rows, minlength=p.m).cpu()


def survey(x, weight):
    # Census size is bounded to 128 rows and the known checkpoint half packs.
    if x.shape[0] > 128 or weight.shape[0] > 6144:
        raise ValueError("census geometry exceeds the resource bound")
    p = Pipeline(x, weight, fallback_capacity=len(x)*len(weight))
    low_a = torch.empty((p.m, 2), dtype=torch.int32, device=x.device)
    low_b = torch.empty((p.n, 2), dtype=torch.int32, device=x.device)
    run_pack(x, p.digits, p.meta, low_a)
    run_pack(weight, p.weight_digits, p.weight_meta, low_b)
    gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128)
    p.certification()
    full = counts_by_row(p)
    gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128, omit_low_product=True)
    p.certification(low_a=low_a, low_b=low_b)
    sparse = counts_by_row(p)
    if (sparse < full).any():
        raise RuntimeError("widened interval unexpectedly admitted an original ambiguous cell")
    # These features depend on magnitudes only. They are observations, not gates.
    meta, low = p.meta.cpu(), low_a.cpu()
    features = [
        dict(row=i, quantum_exponent=int(meta[i, 0]), sum_coarse=int(meta[i, 1]) & 0xFFFFFFFF,
             max_coarse=int(meta[i, 2]), sum_tail=int(meta[i, 3]), max_tail=int(meta[i, 4]),
             sum_low=int(low[i, 0]), max_low=int(low[i, 1]),
             full=int(full[i]), sparse=int(sparse[i]))
        for i in range(p.m)
    ]
    return dict(m=p.m, n=p.n, k=p.k, rows=features, full=int(full.sum()), sparse=int(sparse.sum()))


def sign_counterexample():
    # Exact ± large terms cancel only in the second matrix, with every
    # recorded packed magnitude statistic held fixed.
    x = torch.zeros((8, 2048), device="cuda", dtype=torch.bfloat16)
    x[:, :3] = torch.tensor([1.0, 2.0**-22, 1.0], device=x.device, dtype=x.dtype)
    w = torch.ones((64, 2048), device=x.device, dtype=x.dtype)
    first = survey(x, w)
    x[:, 2].neg_()
    second = survey(x, w)
    for a, b in zip(first["rows"], second["rows"], strict=True):
        if any(a[key] != b[key] for key in a.keys() - {"full", "sparse"}):
            raise RuntimeError("counterexample did not hold packing magnitudes fixed")
    if first["full"] != 0 or second["full"] != second["m"] * second["n"]:
        raise RuntimeError("counterexample did not separate exact repair pressure")
    return dict(first=first, second=second)


def unsigned_coarse_control():
    x = torch.ones((1, 2048), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((64, 2048), device=x.device, dtype=x.dtype)
    # Nine doubled lanes and one tiny lane put the exact dot just above a BF16
    # midpoint. The 1-valued row's 21-bit coarse magnitudes sum to 2**31.
    w[:, :9] = 2
    w[:, 9] = 2.0**-22
    exact = exact_dot_bf16(words(x)[0], words(w[:1])[0])
    outcomes = []
    for lhs, rhs in ((x, w), (w[:1].contiguous(), x.expand_as(w).contiguous())):
        baseline = Pipeline(lhs, rhs, fallback_capacity=64)
        baseline.packing()
        baseline.product()
        baseline.certification()
        if int(baseline.count) != 64:
            raise RuntimeError("certificate failed to defer the unsigned-width midpoint")
        baseline.fallback()
        if words(baseline.output)[0] != [exact] * 64:
            raise RuntimeError("midpoint fallback did not agree with the independent oracle")
        outcome = dict(a_coarse=int(baseline.meta[0, 1]) & 0xFFFFFFFF,
                       b_coarse=int(baseline.weight_meta[0, 1]) & 0xFFFFFFFF,
                       deferred=int(baseline.count), output_word=exact)
        if max(outcome["a_coarse"], outcome["b_coarse"]) != 2**31:
            raise RuntimeError("unsigned width fixture failed to reach 2**31")
        outcomes.append(outcome)
    x.fill_(255 / 128)
    w.zero_()
    w[:, :1026] = 2
    w[:, 1026] = 2**-6
    w[:, 1027:1539] = 2**-22
    exact = exact_dot_bf16(words(x)[0], words(w[:1])[0])
    if exact != 0x4580:
        raise RuntimeError("unsigned-width false-acceptance fixture lost its oracle")
    for lhs, rhs in ((x, w), (w[:1].contiguous(), x.expand_as(w).contiguous())):
        p = Pipeline(lhs, rhs, fallback_capacity=64)
        p.packing()
        p.product()
        p.certification()
        if int(p.count) != 64:
            raise RuntimeError("unsigned-width false-acceptance fixture failed to defer")
        p.fallback()
        if words(p.output)[0] != [exact] * 64:
            raise RuntimeError("unsigned-width false-acceptance fixture rounded incorrectly")
        outcomes.append(dict(a_coarse=int(p.meta[0, 1]) & 0xFFFFFFFF,
                             b_coarse=int(p.weight_meta[0, 1]) & 0xFFFFFFFF,
                             deferred=int(p.count), output_word=exact,
                             previous_signed_radius_word=0x457F))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    cpu_w = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    w = cpu_w.cuda()
    print(json.dumps(dict(family=args.family, holdout=args.holdout,
                          weight_sha256=fingerprint(cpu_w), sign_control=sign_counterexample(),
                          unsigned_coarse=unsigned_coarse_control())), flush=True)
    for seed in (5120, 7211):
        original = torch.randn((128, 2048), generator=torch.Generator().manual_seed(seed),
                               dtype=torch.bfloat16).cuda()
        for name in ("ordinary", "amplitude", "lanes_9", "lanes_18", "outlier"):
            x = original.clone()
            if name == "amplitude":
                x[::2] *= 8
                x[1::2] *= 0.125
            if name in ("lanes_9", "lanes_18"):
                x[:, 1::4] *= 2**(-9 if name == "lanes_9" else -18)
            if name == "outlier":
                x[:, 0] *= 256
            print(json.dumps(dict(name=name, seed=seed, **survey(x, w))), flush=True)


if __name__ == "__main__":
    main()

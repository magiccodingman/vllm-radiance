"""Compare selective low-product reconstruction with full BF16 fallback."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import Pipeline, eval_certificate, load_checkpoint_weights, run_pack, same_bits
from bf16_digit_center import gpu_dot
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def radius_width_control():
    center = torch.tensor([[1 << 32]], device="cuda", dtype=torch.int64)
    meta = torch.tensor([[-16, 0, 0, 0, 0, 1]], device="cuda", dtype=torch.int32)
    output = torch.empty((1, 1), device="cuda", dtype=torch.int16)
    indices = torch.empty(1, device="cuda", dtype=torch.int32)
    count = torch.zeros((), device="cuda", dtype=torch.int32)
    outcomes = []
    for radius, expected_word, deferred in ((0, 0x3F80, 0), (2048*127**2, 0x7FC0, 1)):
        count.zero_()
        eval_certificate[(1,)](center, meta, meta, output, indices, count, 1, 1, 1, 128,
                              radius, num_warps=4)
        observed = int(output)
        if observed != expected_word or int(count) != deferred:
            raise RuntimeError("64-bit certificate radius boundary mismatch")
        outcomes.append(dict(radius=radius, word=observed, deferred=deferred))
    return outcomes


def cancellation_controls():
    x = torch.zeros((8, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((64, 2048), dtype=torch.bfloat16, device="cuda")
    x[:, :3] = torch.tensor([2.0**60, 1.0, -(2.0**60)], dtype=x.dtype, device=x.device)
    x[1::2].neg_()
    target = torch.tensor([1, -1] * 4, dtype=x.dtype, device=x.device)
    results = []
    for capacity in (x.shape[0] * w.shape[0], 64):
        p = Pipeline(x, w, fallback_capacity=capacity)
        residual = torch.empty(min(512, capacity), dtype=torch.int32, device=x.device)
        sa = torch.empty((len(x), 2), dtype=torch.int32, device=x.device)
        sw = torch.empty((len(w), 2), dtype=torch.int32, device=x.device)
        run_pack(x, p.digits, p.meta, sa)
        run_pack(w, p.weight_digits, p.weight_meta, sw)
        gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128, omit_low_product=True)
        p.certification(low_a=sa, low_b=sw)
        queued = int(p.count)
        p.correct_sparse_center(residual, collect_stats=True)
        if capacity == 64:
            if queued <= capacity or not (p.output.view(torch.int16) == 0x7FC0).all():
                raise RuntimeError("true over-capacity cancellation did not reject")
            results.append(dict(capacity=capacity, queued=queued, all_rejected=True))
        else:
            if queued != p.output.numel() or not same_bits(p.output, target[:, None].expand_as(p.output)):
                raise RuntimeError("admitted cancellation failed exact output")
            results.append(dict(capacity=capacity, queued=queued, exact_calls=int(residual.sum())))
    return results


def panel(cpu_weight, rows, stress=False, grid_screen=False, wide_fallback_screen=False):
    rng = torch.Generator().manual_seed(5120)
    x = torch.randn((rows, 2048), generator=rng, dtype=torch.bfloat16).cuda()
    if stress:
        # Keep the same RNG and weights. Make one quarter of lanes 9 or
        # 18 exponents smaller on alternating rows, and vary row amplitude.
        x[::2, 1::4] *= 2**-9
        x[1::2, 1::4] *= 2**-18
        x[::4] *= 2**5
        x[2::4] *= 2**-5
    w = cpu_weight.cuda()
    p = Pipeline(x, w, fallback_capacity=rows * len(w) // 8)
    residual = torch.empty(min(512, p.capacity), dtype=torch.int32, device=x.device)
    low_a = torch.empty((rows, 2), dtype=torch.int32, device=x.device)
    low_b = torch.empty((len(w), 2), dtype=torch.int32, device=x.device)
    run_pack(w, p.weight_digits, p.weight_meta, low_b)
    p.run()
    exact = p.output.clone()
    if not torch.isfinite(exact).all():
        if not stress:
            raise RuntimeError("reference rejected")
        return dict(m=rows, n=len(w), k=p.k, stress=stress, reference_rejected=True,
                    capacity=p.capacity, queued=int(p.count),
                    rejected=int((exact.view(torch.int16) == 0x7FC0).sum()))

    def prepare(omit, tight):
        if tight:
            run_pack(x, p.digits, p.meta, low_a)
        else:
            p.packing()
        gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128, omit_low_product=omit)
        p.certification(extra_coarse_radius=p.k * 127**2 if omit and not tight else 0,
                        low_a=low_a if tight else None, low_b=low_b if tight else None)

    ri, ci = [0, rows - 1], [0, len(w) - 1]
    check_a, check_w = words(x[ri]), words(w[ci])
    observed = words(exact[ri][:, ci])
    if observed != [[exact_dot_bf16(a, b) for b in check_w] for a in check_a]:
        raise RuntimeError("independent oracle rejected staged fixture reference")
    if wide_fallback_screen:
        timings = []
        for extended in (False, True, True, False):
            def resolve():
                p.fallback(narrow_first=True, extended=extended)

            def operation():
                prepare(False, False)
                resolve()

            operation()
            if not same_bits(exact, p.output):
                raise RuntimeError("wider sparse mode changed an ordinary admitted result")
            timings.append(dict(extended=extended, queued=int(p.count),
                                fallback_ms=ms(resolve), full_ms=ms(operation)))
        return dict(m=rows, n=len(w), k=p.k, compared_words=exact.numel(),
                    independent_oracle_checks=4, wide_fallback_screen=timings)

    if grid_screen:
        timings = []
        for programs in (512, 1024, 2048, 4096, 512):
            def resolve():
                p.fallback(narrow_first=True, max_programs=programs)

            def operation():
                prepare(False, False)
                resolve()

            operation()
            if not same_bits(exact, p.output):
                raise RuntimeError("fallback grid changed the exact result")
            timings.append(dict(programs=programs, queued=int(p.count),
                                fallback_ms=ms(resolve), full_ms=ms(operation)))
        return dict(m=rows, n=len(w), k=p.k, stress=stress, compared_words=exact.numel(),
                    independent_oracle_checks=4, grid_screen=timings)

    arms = []
    for omit, correct, tight in ((False, False, False), (True, False, False), (True, True, False),
                                  (True, True, True), (False, False, False)):
        def resolve():
            if correct:
                p.correct_sparse_center(residual)
            else:
                p.fallback(narrow_first=True)

        def operation():
            prepare(omit, tight)
            resolve()

        operation()
        if not same_bits(exact, p.output):
            raise RuntimeError("sparse reconstruction differs from the original exact output")
        queued = int(p.count)
        exact_calls = queued
        if correct:
            p.correct_sparse_center(residual, collect_stats=True)
            exact_calls = int(residual.sum())
            if not same_bits(exact, p.output) or exact_calls > queued:
                raise RuntimeError("instrumented correction differs from the uninstrumented operation")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        x[0].neg_()
        graph.replay()
        if same_bits(exact[0], p.output[0]):
            raise RuntimeError("graph failed changed-input control")
        x[0].neg_()
        graph.replay()
        if not same_bits(exact, p.output):
            raise RuntimeError("graph failed restored-input parity")
        full_ms = [ms(operation) for _ in range(3)]
        resolve_ms = ms(resolve)
        if correct:
            prepare(omit, tight)
            before_reject = p.output.clone()
            recorded = p.count.clone()
            if not (before_reject.view(torch.int16) == 0x7FC0).any():
                raise RuntimeError("capacity control requires deferred outputs")
            p.count.fill_(p.capacity + 1)
            resolve()
            if not same_bits(before_reject, p.output):
                raise RuntimeError("capacity overflow must suppress repair writes")
            p.count.copy_(recorded)
        arms.append(dict(omit=omit, correct=correct, tight=tight, queued=queued, exact_calls=exact_calls,
                         full_ms=full_ms, resolve_ms=resolve_ms, graph_ms=ms(graph.replay)))
    def control():
        prepare(False, False)
        p.fallback(narrow_first=True)

    def candidate():
        prepare(True, True)
        p.correct_sparse_center(residual)

    # Counterbalance launch order after both routes have compiled and warmed.
    paired = []
    for reverse in (False, True, False, True):
        operation_order = (("candidate", candidate), ("control", control)) if reverse else (
            ("control", control), ("candidate", candidate)
        )
        paired.append({name: ms(operation) for name, operation in operation_order})
    return dict(m=rows, n=len(w), k=p.k, stress=stress, compared_words=exact.numel(), independent_oracle_checks=4, arms=arms, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--grid-screen", action="store_true")
    parser.add_argument("--wide-fallback-screen", action="store_true")
    args = parser.parse_args()
    if args.wide_fallback_screen and (args.stress or args.grid_screen):
        parser.error("wide fallback timing uses the ordinary matched geometry")
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    print(json.dumps(dict(family=args.family, holdout=args.holdout, weight_sha256=fingerprint(weights),
                          radius_width_control=radius_width_control(),
                          cancellation=cancellation_controls() if args.stress else None)), flush=True)
    sizes = (1424,) if args.grid_screen or args.wide_fallback_screen else (8, 128, 512, 1424) if args.stress else (8, 1424)
    for rows in sizes:
        print(json.dumps(panel(weights, rows, stress=args.stress, grid_screen=args.grid_screen,
                               wide_fallback_screen=args.wide_fallback_screen)), flush=True)


if __name__ == "__main__":
    main()

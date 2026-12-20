"""Independent raw-word audit of bounded BF16 device certification."""

import argparse
import json
import os
import random

import torch

from bf16_certified_digit_pipeline import Pipeline, run_pack
from bf16_digit_center import gpu_dot
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import _decode, exact_dot_bf16


def audit_packing(operand, digits, metadata, low_stats):
    checked = invalid = 0
    raw = words(operand)
    packed = digits.cpu().tolist()
    meta = metadata.cpu().tolist()
    lows = low_stats.cpu().tolist()
    for r, row in enumerate(raw):
        peak = max((word >> 7) & 255 for word in row)
        valid = peak != 255
        if bool(meta[r][5]) != valid:
            raise RuntimeError("invalid metadata bit")
        if not valid:
            invalid += 1
            continue
        scale = max(peak, 1) - 147
        coarse, tails = [], []
        low_digits = []
        for i, word in enumerate(row):
            mantissa, exponent = _decode(word)
            diff = exponent - scale
            divisor = 1 << max(-diff, 0)
            magnitude, remainder = divmod(abs(mantissa) << max(diff, 0), divisor)
            tail = (256 * remainder + divisor - 1) // divisor
            signed = -magnitude if mantissa < 0 else magnitude
            assembled = sum(packed[d][r][i] * 128**d for d in range(3))
            if assembled != signed:
                raise RuntimeError("coarse signed digits differ from exact integer packing")
            coarse.append(magnitude)
            tails.append(tail)
            low_digits.append(magnitude % 128)
        got = [meta[r][0], meta[r][1] & 0xFFFFFFFF, *meta[r][2:5]]
        expected = [scale, sum(coarse), max(coarse), sum(tails), max(tails)]
        if not 0 <= expected[1] < 2**32 or got != expected:
            raise RuntimeError(f"certificate metadata mismatch at row {r}: {got} != {expected}")
        if lows[r] != [sum(low_digits), max(low_digits)]:
            raise RuntimeError("low-digit stats differ from exact integer packing")
        checked += len(row)
    return dict(operands_checked=checked, nonfinite_rows=invalid)


def oracle_row(lhs, rhs):
    if any(((v >> 7) & 255) == 255 for v in lhs + rhs):
        return 0x7FC0, 0
    spans = [a[1] + b[1] for a, b in zip(map(_decode, lhs), map(_decode, rhs), strict=True)
             if a[0] and b[0]]
    return exact_dot_bf16(lhs, rhs), max(spans) - min(spans) if spans else 0


def words_as_tensor(raw):
    return torch.tensor(raw, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)


def panels():
    m, n, k = 8, 64, 2048
    rng = random.Random(74021)

    def random_words(rows, minimum, maximum):
        return [[(rng.randrange(2) << 15) | (rng.randrange(minimum, maximum + 1) << 7)
                 | rng.randrange(128) for _ in range(k)] for _ in range(rows)]

    yield "signed_subnormal", random_words(m, 0, 2), random_words(n, 96, 130)
    yield "finite_overflow", random_words(m, 238, 254), random_words(n, 238, 254)
    yield "shift_boundaries", random_words(m, 95, 127), random_words(n, 98, 129)
    yield "wide_exponents", random_words(m, 0, 254), random_words(n, 0, 254)
    x, w = random_words(m, 115, 132), random_words(n, 110, 128)
    x[0][0] = 0x7FC1
    w[-1][-1] = 0xFF80
    yield "nonfinite_isolation", x, w
    # Alternating sign pair construction includes exact ±1 residuals
    # and one deliberate span wider than the sparse fallback supports.
    one = 0x3F80
    x = [[(187 << 7), one, (187 << 7) | 0x8000] + [0] * (k - 3) for _ in range(m)]
    x[0][:3] = [(207 << 7), one, (207 << 7) | 0x8000]
    yield "signed_cancellation", x, [[one] * k for _ in range(n)]


def audit(name, input_words, weight_words, extended=False):
    x = words_as_tensor(input_words)
    w = words_as_tensor(weight_words)
    p = Pipeline(x, w, fallback_capacity=x.shape[0]*w.shape[0])
    low_a = torch.empty((p.m, 2), dtype=torch.int32, device=x.device)
    low_b = torch.empty((p.n, 2), dtype=torch.int32, device=x.device)
    run_pack(x, p.digits, p.meta, low_a)
    run_pack(w, p.weight_digits, p.weight_meta, low_b)
    stats = dict(activation=audit_packing(x, p.digits, p.meta, low_a),
                 weight=audit_packing(w, p.weight_digits, p.weight_meta, low_b))
    truth = [[oracle_row(a, b) for b in weight_words] for a in input_words]
    residual = torch.empty(min(512, p.capacity), dtype=torch.int32, device=x.device)

    def check(output, limit=63):
        got = words(output)
        admitted = unsupported = invalid = 0
        for row, ref in zip(got, truth, strict=True):
            for actual, (expected, span) in zip(row, ref, strict=True):
                if expected == 0x7FC0:
                    if actual != expected:
                        raise RuntimeError("a nonfinite operand contaminated the result")
                    invalid += 1
                elif actual == 0x7FC0 and span > limit:
                    unsupported += 1
                elif actual == expected:
                    admitted += 1
                else:
                    raise RuntimeError(f"{name}: got {actual:#06x}, expected {expected:#06x}")
        return dict(admitted=admitted, unsupported=unsupported, invalid=invalid)

    p.run()
    baseline = check(p.output)
    gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128, omit_low_product=True)
    p.certification(low_a=low_a, low_b=low_b)
    p.correct_sparse_center(residual)
    sparse = check(p.output)
    pf = Pipeline(x, w, fallback_capacity=p.capacity, fused=True)
    pf.run()
    fused = check(pf.output)
    if name == "signed_cancellation" and min(baseline["unsupported"], sparse["unsupported"],
                                             fused["unsupported"]) < len(w):
        raise RuntimeError("known too-wide cancellation span was falsely admitted")
    extra = {}
    if extended:
        p.product()
        p.certification()
        p.fallback(narrow_first=True, extended=True)
        extra["extended_staged"] = check(p.output, limit=100)
        gpu_dot(p.digits, p.weight_digits, p.center, (32, 64), block_k=128, omit_low_product=True)
        p.certification(low_a=low_a, low_b=low_b)
        p.correct_sparse_center(residual, extended=True)
        extra["extended_sparse"] = check(p.output, limit=100)
    return dict(name=name, **stats, baseline=baseline, sparse=sparse, fused=fused, **extra)


def extended_boundaries():
    k, n = 2048, 64
    spans = (36, 37, 63, 64, 80, 100, 101, 120)
    input_words = []
    for i, span in enumerate(spans):
        power = (127 + span) << 7
        sign = (i % 2) << 15
        input_words.append([power | sign, 0x3F80 | sign, power | (sign ^ 0x8000)] + [0] * (k - 3))
    w = [[0x3F80] * k for _ in range(n)]
    a, b = words_as_tensor(input_words), words_as_tensor(w)
    p = Pipeline(a, b, fallback_capacity=len(spans)*n)

    def run(extended):
        p.packing()
        p.product()
        p.certification()
        p.fallback(narrow_first=True, extended=extended)

    receipt = []
    for extended in (False, True):
        limit = 100 if extended else 63
        expected = [exact_dot_bf16(row, w[0]) if span <= limit else 0x7FC0
                    for row, span in zip(input_words, spans, strict=True)]
        run(extended)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(extended)
        a[0].neg_()
        graph.replay()
        if words(p.output[0:1])[0] != [expected[0] ^ 0x8000] * n:
            raise RuntimeError("extended graph failed changed-input cancellation")
        a[0].neg_()
        graph.replay()
        if words(p.output) != [[word] * n for word in expected]:
            raise RuntimeError("extended fallback span boundary did not match the oracle")
        receipt.append(dict(limit=limit, words=expected))
    return dict(spans=spans, lanes=n, arms=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    if args.extended:
        print(json.dumps(dict(extended_boundaries=extended_boundaries())), flush=True)
    for name, inp, weight in panels():
        print(json.dumps(audit(name, inp, weight, extended=args.extended)), flush=True)


if __name__ == "__main__":
    main()

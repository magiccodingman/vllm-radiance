"""Unsigned K2048 certificate regression from MHM-005 f6dccba."""
import json
import torch
from bf16_certified_digit_pipeline import Pipeline
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16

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


if __name__ == "__main__":
    print(json.dumps(unsigned_coarse_control()))

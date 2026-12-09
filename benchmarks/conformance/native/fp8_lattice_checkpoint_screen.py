"""Measure sufficient binary32 exactness bounds on official FP8 expert blocks."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
from safetensors import safe_open

from qwen_r9700_lab.bf16_dot_reference import round_scaled_bf16

COMPONENTS = (
    "model.language_model.layers.4.mlp.experts.0.gate_proj",
    "model.language_model.layers.4.mlp.experts.137.up_proj",
    "model.language_model.layers.11.mlp.experts.64.down_proj",
    "mtp.layers.0.mlp.experts.0.down_proj",
)
BLOCK = 128


def e4m3_integer(word):
    """Decode E4M3FN as a signed integer in units of 2**-9."""
    if not 0 <= word <= 255 or word & 127 == 127:
        raise ValueError("expected finite E4M3FN")
    exponent = (word >> 3) & 15
    significand = (word & 7) + (8 if exponent else 0)
    return (-significand if word & 128 else significand) << max(0, exponent - 1)


def normalize(values):
    """Strip common powers of two without changing the represented vector."""
    mask = 0
    for value in values:
        mask |= abs(value)
    low = (mask & -mask).bit_length() - 1 if mask else 0
    return [value >> low for value in values], low


def exact_partial(a, b):
    x, ax = normalize(a)
    w, wx = normalize(b)
    xa, wa = [abs(v) for v in x], [abs(v) for v in w]
    bound = min(sum(xa) * max(wa), sum(wa) * max(xa))
    total = sum(i * j for i, j in zip(x, w, strict=True))
    absolute_sum = sum(i * j for i, j in zip(xa, wa, strict=True))
    return total, ax + wx - 18, bound, absolute_sum


def scale_words(values):
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("invalid stored block scale")
    ratios = [value.as_integer_ratio() for value in values]
    compact = [normalize((num,))[0][0] for num, _ in ratios]
    return dict(count=len(values), powers_of_two=compact.count(1),
                max_significand_bits=max(num.bit_length() for num in compact))


def check_reference(lhs, rhs, activation_scales, weight_scales):
    exact = Fraction()
    rational = Fraction()
    for start in range(0, len(lhs), BLOCK):
        stop = start + BLOCK
        a = [e4m3_integer(v) for v in lhs[start:stop]]
        b = [e4m3_integer(v) for v in rhs[start:stop]]
        total, exponent, _, _ = exact_partial(a, b)
        block_id = start // BLOCK
        scale = Fraction(activation_scales[block_id]) * Fraction(weight_scales[block_id])
        exact += total * Fraction(2) ** exponent * scale
        # Decode independently with PyTorch's dtype conversion, then sum rationals.
        tx = torch.tensor(lhs[start:stop], dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        tw = torch.tensor(rhs[start:stop], dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        rational += sum(Fraction(x) * Fraction(w) for x, w in zip(tx.tolist(), tw.tolist(), strict=True)) * scale
    if exact != rational:
        raise RuntimeError("raw-code lattice did not reproduce independent rational sum")
    shift = exact.denominator.bit_length() - 1
    return round_scaled_bf16(exact.numerator, -shift)


def panel(root, index, key):
    wk, sk = key + ".weight", key + ".weight_scale_inv"
    with safe_open(root / index[wk], framework="pt", device="cpu") as file:
        view = file.get_slice(wk)
        n, k = view.get_shape()
        if view.get_dtype() != "F8_E4M3" or n % BLOCK or k % BLOCK:
            raise ValueError("expected checkpoint block-scaled E4M3")
        rows = sorted(set(range(0, n, max(1, n // 32))) | {n - 1})
        sampled = torch.stack([view[row:row+1].view(torch.uint8)[0] for row in rows])
    with safe_open(root / index[sk], framework="pt", device="cpu") as file:
        scales = file.get_tensor(sk)
    if scales.dtype != torch.float32 or scales.shape != (n // BLOCK, k // BLOCK):
        raise ValueError("expected the logical 128x128 FP32 scale grid")
    generator = torch.Generator().manual_seed(7605)
    activations = torch.randn((8, k // BLOCK, BLOCK), generator=generator)
    synthetic_scale = activations.abs().amax(dim=-1, keepdim=True) / 448
    codes = (activations / synthetic_scale).to(torch.float8_e4m3fn).view(torch.uint8)
    activation_rows = codes.flatten(1).tolist()
    weight_rows = sampled.tolist()
    counts = []
    for block in (16, 32, 64, 128):
        trials = sufficient = tight = 0
        sizes = []
        for a in activation_rows:
            lhs = [e4m3_integer(v) for v in a]
            for b in weight_rows:
                rhs = [e4m3_integer(v) for v in b]
                for offset in range(0, k, block):
                    _, _, bound, absolute = exact_partial(lhs[offset:offset+block], rhs[offset:offset+block])
                    trials += 1
                    sufficient += bound <= 2**24
                    tight += absolute <= 2**24
                    sizes.append(bound.bit_length())
        counts.append(dict(k_partial=block, trials=trials, l1_linf_admitted=sufficient,
                           abs_product_admitted=tight, median_bound_bits=statistics.median(sizes)))
    references = [
        check_reference(activation_rows[j], weight_rows[j], synthetic_scale[j, :, 0].tolist(),
                        scales[rows[j] // BLOCK].tolist())
        for j in range(4)
    ]
    return dict(weight_shape=[n, k], scale_shape=list(scales.shape),
                weight_sample_sha256=hashlib.sha256(bytes(sampled.flatten().tolist())).hexdigest(),
                scale_digest=hashlib.sha256(scales.numpy().tobytes()).hexdigest(),
                scale=scale_words(scales.flatten().tolist()), weight_rows=len(rows),
                activation_rows=len(activation_rows), counts=counts,
                independent_rational_checks=len(references), bf16_words=references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    raw = (args.checkpoint_root / "model.safetensors.index.json").read_bytes()
    index = json.loads(raw)["weight_map"]
    print(json.dumps(dict(index_sha256=hashlib.sha256(raw).hexdigest(),
                          cases={key: panel(args.checkpoint_root, index, key) for key in COMPONENTS}),
                     indent=2))


if __name__ == "__main__":
    main()

"""Exact integer residual bounds for a truncated BF16 dot-product center."""

from dataclasses import dataclass
from math import isqrt

from .bf16_dot_reference import _decode, round_scaled_bf16


def _norms(values):
    return sum(map(abs, values)), max(map(abs, values), default=0), sum(v * v for v in values)


def _radius(lhs, rhs):
    l1, linf, l2_square = lhs
    r1, rinf, r2_square = rhs
    squared = l2_square * r2_square
    root = isqrt(squared)
    return min(l1 * rinf, linf * r1, root + (root * root != squared))


@dataclass(frozen=True)
class TruncatedVector:
    coarse: tuple[int, ...]
    original_norms: tuple[int, int, int]
    coarse_norms: tuple[int, int, int]
    residual_norms: tuple[int, int, int]


def truncate(words, bits, *, balanced=False):
    """Truncate away low bits on a row-wide binary scale, toward zero."""
    if not 1 <= bits <= 28:
        raise ValueError("unsupported digit budget")
    values = tuple(mantissa << (power + 133) for mantissa, power in map(_decode, words))
    peak = max(map(abs, values), default=0)
    shift = max(0, peak.bit_length() - bits)
    if balanced:
        if bits != 20:
            raise ValueError("balanced radix screen requires a 20-bit budget")
        if (peak >> shift) > 63 * (1 + 128 + 128**2):
            shift += 1
    coarse = tuple((-1 if v < 0 else 1) * ((abs(v) >> shift) << shift) for v in values)
    residual = tuple(a - b for a, b in zip(values, coarse, strict=True))
    return TruncatedVector(coarse, _norms(values), _norms(coarse), _norms(residual))


def certified_word(lhs, rhs):
    """Return BF16 word or None when an exact fallback is required.

    All integers share the BF16 minimum subnormal scale. For x=x0+rx
    and w=w0+rw, the exact residual is rx*w + x0*rw. Hölder and
    Cauchy–Schwarz bounds use the cached row/column norms.
    """
    center = sum(a * b for a, b in zip(lhs.coarse, rhs.coarse, strict=True))
    radius = _radius(lhs.residual_norms, rhs.original_norms) + _radius(lhs.coarse_norms, rhs.residual_norms)
    lower = round_scaled_bf16(center - radius, -266)
    upper = round_scaled_bf16(center + radius, -266)
    return lower if lower == upper else None

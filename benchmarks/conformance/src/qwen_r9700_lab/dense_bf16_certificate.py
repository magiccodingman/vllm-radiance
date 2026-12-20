"""CPU binary64 interval certificate for finite BF16 linear projections."""
import numpy as np

from .bf16_dot_reference import exact_dot_bf16


def direct_bf16_words(values):
    """NumPy implementation of linear_policy_evidence.round_fp64_to_bf16."""
    if values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("expected finite binary64 values")
    magnitude = np.abs(values)
    fraction, exponent = np.frexp(magnitude)
    normal = (exponent + 125) * 128 + np.rint(fraction * 256).astype(np.int32)
    subnormal = np.rint(np.ldexp(np.minimum(magnitude, 2.0**-126), 133)).astype(np.int32)
    payload = np.where((magnitude != 0) & (exponent >= -125), normal, subnormal)
    return np.minimum(payload, 0x7f80).astype(np.uint16) | (np.signbit(values).astype(np.uint16) << 15)


def expand(words):
    """Decode the raw sign, exponent and significand without intermediate FP32."""
    if words.ndim != 2 or words.dtype != np.dtype("<u2"):
        raise ValueError("expected a matrix of little-endian BF16 words")
    exponent = ((words >> 7) & 255).astype(np.int32)
    if np.any(exponent == 255):
        raise ValueError("nonfinite BF16 operand")
    significand = (words & 127).astype(np.float64) + 128 * (exponent != 0)
    magnitude = np.ldexp(significand, np.maximum(1, exponent) - 134)
    return np.where(words & 0x8000, -magnitude, magnitude)


def certified_tiles(lhs, rhs, *, tile_rows=16):
    """Yield offset, exactly rounded BF16 words and integer fallback count per tile.

    Classical binary64 GEMM with finite BF16 operands has exact binary64 products.
    For K additions the error is at most gamma_K * sum(abs(products)), for
    gamma_K = K*u/(1-K*u), u=2^-53. With K<=8192, gamma_K <= 2*K*u.
    Each row/column max product is exact (at most 16 significant bits).
    P = next power of two >= K, so radius = max_product * P^2 * 2^-52
    bounds the error with exact power-of-two scaling. Finite BF16 dot
    intermediates and nonzero radii are always normal binary64 at this K.
    Only equal rounded outward endpoints certify a word. The exact integer
    path resolves boundaries, signed zero, ties and cancellation.
    """
    if not 1 <= tile_rows <= 64 or lhs.ndim != 2 or rhs.ndim != 2:
        raise ValueError("invalid input shape or bounded tile size")
    k = lhs.shape[1]
    if rhs.shape[1] != k or not 1 <= k <= 8192:
        raise ValueError("invalid reduction width")
    weight = expand(rhs)
    max_weight = np.max(np.abs(weight), axis=1)
    bound_exponent = 2 * (k - 1).bit_length() - 52
    for start in range(0, len(lhs), tile_rows):
        raw = lhs[start:start + tile_rows]
        values = expand(raw)
        center = values @ weight.T
        radius = np.ldexp(np.max(np.abs(values), axis=1)[:, None] * max_weight, bound_exponent)
        lower = direct_bf16_words(np.nextafter(center - radius, -np.inf))
        upper = direct_bf16_words(np.nextafter(center + radius, np.inf))
        # Identically zero products have exact sum +0 including signed zero.
        lower[radius == 0] = upper[radius == 0] = 0
        ambiguous = np.argwhere(lower != upper)
        for row, col in ambiguous:
            lower[row, col] = exact_dot_bf16(raw[row].tolist(), rhs[col].tolist())
        yield start, lower.astype("<u2", copy=False), len(ambiguous)

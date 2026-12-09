"""Independent finite BF16 dot products, rounded once to BF16 (RNE)."""

from collections.abc import Iterable


def _decode(word: int) -> tuple[int, int]:
    if not 0 <= word <= 0xFFFF:
        raise ValueError("expected a raw BF16 word")
    exponent = (word >> 7) & 0xFF
    if exponent == 0xFF:
        raise ValueError("nonfinite BF16 operand")
    significand = (word & 0x7F) + (128 if exponent else 0)
    return (-significand if word & 0x8000 else significand), max(exponent, 1) - 134


def _round_shift(value: int, shift: int) -> int:
    if shift <= 0:
        return value << -shift
    quotient, remainder = divmod(value, 1 << shift)
    half = 1 << (shift - 1)
    return quotient + int(remainder > half or (remainder == half and quotient & 1))


def exact_dot_bf16(lhs: Iterable[int], rhs: Iterable[int]) -> int:
    """Return the output bit pattern. Exact cancellation is positive zero.

    Products are integers in units of 2**-266, including subnormal inputs.
    Signed underflow and overflow round to signed zero or infinity.
    """
    total = 0
    for a, b in zip(lhs, rhs, strict=True):
        x, xe = _decode(a)
        y, ye = _decode(b)
        total += (x * y) << (xe + ye + 266)

    return round_scaled_bf16(total, -266)


def round_scaled_bf16(total: int, scale: int) -> int:
    """Round an exact signed integer times a power of two directly to BF16."""
    if not total:
        return 0
    sign = 0x8000 if total < 0 else 0
    magnitude = abs(total)
    exponent = magnitude.bit_length() - 1 + scale
    if exponent < -126:
        return sign | _round_shift(magnitude, -133 - scale)

    mantissa = _round_shift(magnitude, exponent - 7 - scale)
    if mantissa == 256:
        exponent += 1
        mantissa = 128
    if exponent > 127:
        return sign | 0x7F80
    return sign | ((exponent + 127) << 7) | (mantissa - 128)

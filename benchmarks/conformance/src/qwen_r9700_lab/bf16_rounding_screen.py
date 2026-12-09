"""Conditional rounding-cell screen for ordinary FP32 dot products."""

import math
import struct


def _bf16_float(word: int) -> float:
    return struct.unpack(">f", struct.pack(">I", word << 16))[0]


def inside_rounding_cell(center: float, radius: float, word: int) -> bool:
    """True when a closed interval is strictly inside a normal BF16 cell."""
    if not math.isfinite(center) or not math.isfinite(radius) or radius < 0:
        return False
    magnitude = word & 0x7FFF
    # Leave zero, subnormals and the overflow boundary to a reference path.
    if not 0x0080 <= magnitude < 0x7F7F:
        return False
    if word & 0x8000:
        center = -center
    value = _bf16_float(magnitude)
    lower = (value + _bf16_float(magnitude - 1)) / 2
    upper = (value + _bf16_float(magnitude + 1)) / 2
    return lower < math.nextafter(center - radius, -math.inf) and (
        math.nextafter(center + radius, math.inf) < upper
    )


def fp32_radius(abs_product_sum: float, terms: int, depth: int) -> float:
    """Conditional bound assuming FP32 RN and depth-bounded accumulation.

    abs_product_sum is accumulated in FP64. Inflate it for that summation
    and allow loss of up to one FP32 normal-min value per arithmetic step.
    The caller must reject nonfinite operands and possible FP32 overflow.
    """
    limit = (2.0 - 2.0**-23) * 2.0**127
    if not math.isfinite(abs_product_sum) or not 0 <= abs_product_sum < limit / 2:
        return math.inf
    if not 0 < depth <= 2 * terms or depth >= 2**24:
        raise ValueError("unsupported dot-product depth")
    u_depth = math.ldexp(depth, -24)
    gamma = u_depth / (1 - u_depth)
    upper_abs = abs_product_sum / (1 - math.ldexp(terms, -53))
    return math.nextafter(
        gamma * (upper_abs + math.ldexp(terms * 2, -126)), math.inf
    ) + math.ldexp(terms * 2, -126)

"""Exact representability screen for BF16 product lattices."""

from dataclasses import dataclass

from .bf16_dot_reference import _decode


@dataclass(frozen=True)
class ProductLattice:
    quantum_exponent: int
    absolute_units: int

    def exact_for_normal_accumulation(self, precision, min_normal, max_exponent):
        """Bound products and all partial sums for any binary reduction order."""
        if not self.absolute_units:
            return True
        return (self.absolute_units <= 1 << precision
                and self.quantum_exponent >= min_normal
                and self.quantum_exponent + self.absolute_units.bit_length() - 1 <= max_exponent)


def product_lattice(lhs, rhs):
    """Use the largest common power-of-two quantum of all nonzero products."""
    nonzero = []
    for (a, ae), (b, be) in zip(lhs, rhs, strict=True):
        product = abs(a * b)
        if product:
            trailing = (product & -product).bit_length() - 1
            nonzero.append((product >> trailing, ae + be + trailing))
    if not nonzero:
        return ProductLattice(0, 0)
    base = min(power for _, power in nonzero)
    absolute = sum(significand << (power - base) for significand, power in nonzero)
    return ProductLattice(base, absolute)


def decode_operands(words):
    return [_decode(word) for word in words]

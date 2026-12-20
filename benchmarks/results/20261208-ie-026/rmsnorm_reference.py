"""Resolve BF16 midpoint disagreements without a float32 intermediate."""

from decimal import Decimal, localcontext


def norm_word_distances(hidden, residual, weight, epsilon, comparisons):
    """Return distances from the unrounded result to each proposed BF16 word."""
    with localcontext() as context:
        context.prec = 100
        summed = [
            Decimal.from_float(float(x)) + Decimal.from_float(float(r))
            for x, r in zip(hidden, residual, strict=True)
        ]
        scale = (sum(x * x for x in summed) / len(summed) + Decimal(str(epsilon))).sqrt()
        return {
            index: tuple(
                abs(
                    summed[index] / scale * (1 + Decimal.from_float(float(weight[index])))
                    - Decimal.from_float(float(candidate))
                )
                for candidate in candidates
            )
            for index, candidates in comparisons.items()
        }

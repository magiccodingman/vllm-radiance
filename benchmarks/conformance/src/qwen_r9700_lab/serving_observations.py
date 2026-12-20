"""Compare partial serving observations without asserting forced-token coverage."""

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from .diagnostic_contract import Boundary, Observation


@dataclass(frozen=True)
class ServingObservation:
    witness: Hashable
    observation: Observation


@dataclass(frozen=True)
class Comparison:
    witness: Hashable
    position: int
    boundary: Boundary
    status: str


def compare_partial(
    left: Iterable[ServingObservation],
    right: Iterable[ServingObservation],
) -> list[Comparison]:
    """Preserve missing, ambiguous and nonfinite observations in the result.

    The caller must align witnesses to the same logical request, rank and token
    history before calling this function. Output order follows observed order,
    so callers requiring execution order must supply ordered boundaries.
    """
    def index(rows):
        result = defaultdict(set)
        for row in rows:
            observed = row.observation
            record = observed.document()
            key = (row.witness, observed.position, observed.boundary)
            result[key].add((record["value_sha256"], record["nonfinite"]))
        return result

    a, b = index(left), index(right)
    comparisons = []
    for key in dict.fromkeys((*a, *b)):
        if key not in a:
            status = "right_only"
        elif key not in b:
            status = "left_only"
        elif len(a[key]) != 1 or len(b[key]) != 1:
            status = "ambiguous"
        else:
            (x, x_nonfinite), = a[key]
            (y, y_nonfinite), = b[key]
            if x_nonfinite or y_nonfinite:
                status = "nonfinite"
            else:
                status = "exact_digest" if x == y else "different"
        comparisons.append(Comparison(*key, status))
    return comparisons

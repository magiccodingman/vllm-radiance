"""CPU reference for the compressed QSA selector's ReLU dot-product score."""

import math


def qsa_fp64_scores(query, keys):
    """Compute unclipped-precision scores from the operands read by the selector."""
    if query.ndim != 2 or keys.ndim != 2 or not query.shape[0] or not keys.shape[0]:
        raise ValueError("expected nonempty [heads, dim] query and [blocks, dim] keys")
    if not query.shape[1] or query.shape[1] != keys.shape[1]:
        raise ValueError("query and key dimensions differ")
    if query.device.type != "cpu" or keys.device.type != "cpu":
        raise ValueError("the independent reference requires CPU tensors")
    return (query.double() @ keys.double().T).clamp_min(0).sum(0) / math.sqrt(query.shape[1])


def qsa_fsum_score(query, key):
    """Cross-check a single compressed block with independent scalar reductions."""
    dots = (math.fsum(q * k for q, k in zip(head, key, strict=True)) for head in query)
    return math.fsum(max(dot, 0.0) for dot in dots) / math.sqrt(len(key))

"""Preflight private native cache mirrors while retaining the inner layout."""

from math import prod

from .diagnostic_contract import DiagnosticError


def compact_slot_layout(shape, strides, slots, element_bytes, byte_limit):
    """Return logical shape, element strides and exact backing byte span."""
    if (len(shape) != len(strides) or len(shape) < 2
            or any(type(n) is not int or n <= 0 for n in (*shape, *strides, slots, element_bytes, byte_limit))):
        raise DiagnosticError("invalid native cache dimensions or allocation limits")
    inner = sorted(zip(strides[1:], shape[1:]))
    span = 1
    for stride, length in inner:
        if length > 1:
            if stride < span:
                raise DiagnosticError("overlapping native cache inner layout")
            span += (length - 1) * stride
    if span < prod(shape[1:]) or strides[0] < span:
        raise DiagnosticError("native source slots overlap")
    byte_span = slots * span * element_bytes
    if byte_span > byte_limit:
        raise DiagnosticError("compact native state exceeds preflight byte limit")
    return (slots, *shape[1:]), (span, *strides[1:]), byte_span


def compare_native_state_outputs(observed, outputs, *, token_axis, first, end):
    """Check faithful remapping, independent negatives, and peer isolation."""
    import torch

    names = {"stock", "reference", "wrong_position", "stale"}
    if set(outputs) != names or not 0 <= token_axis < observed.ndim:
        raise DiagnosticError("incomplete native state replay operands")
    if not 0 <= first < end <= observed.shape[token_axis]:
        raise DiagnosticError("invalid native state owner interval")
    for output in outputs.values():
        if output.shape != observed.shape or output.dtype != observed.dtype:
            raise DiagnosticError("native state replay output ABI differs")

    def token_differences(a, b):
        a = a.movedim(token_axis, 0).contiguous().view(torch.uint8).flatten(1)
        b = b.movedim(token_axis, 0).contiguous().view(torch.uint8).flatten(1)
        return (a != b).any(dim=1)

    stock = token_differences(observed, outputs["stock"])
    comparisons = {}
    for name in ("reference", "wrong_position", "stale"):
        differences = token_differences(outputs["stock"], outputs[name])
        owner = int(differences[first:end].sum())
        comparisons[name] = {"owner_rows_changed": owner, "peer_rows_changed": int(differences.sum()) - owner}
    return {
        "uninjected_matches_live": not bool(stock.any()),
        **comparisons,
        "qualified": (
            not bool(stock.any())
            and all(not v["peer_rows_changed"] for v in comparisons.values())
            and all(comparisons[name]["owner_rows_changed"] > 0 for name in ("wrong_position", "stale"))
        ),
    }

"""Translate stable request ownership into scheduler-slot projection bounds."""

from collections.abc import Mapping, Sequence

from .natural_telemetry import exact_native_id


DISABLED = (-1, -1)


def projection_owner(request, plan):
    """Bind a scheduled completion or explicitly tagged chat to one owner."""
    is_chat = request.startswith("chatcmpl-")
    native = request.removeprefix("chatcmpl-") if is_chat else request
    matches = [owner for owner in plan
               if owner.startswith("ie024-chat-") == is_chat and exact_native_id(native, owner)]
    if len(matches) > 1:
        raise ValueError("ambiguous projection owner")
    return matches[0] if matches else None


def projection_bounds(
    requests: Sequence[str],
    plan: Mapping[str, tuple[int, int]],
    *,
    padded_requests: int,
) -> tuple[tuple[int, int], ...]:
    """Return one inclusive bound per slot, including disabled padding.

    The runtime must expand these bounds with the actual device query spans
    and positions. CPU-scheduled row counts can differ under adaptive verification.
    """
    if padded_requests < len(requests) or len(set(requests)) != len(requests):
        raise ValueError("invalid scheduled request slots")
    for owner, (start, end) in plan.items():
        if not owner or type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("invalid projection owner bounds")

    entries = []
    for request in requests:
        owner = projection_owner(request, plan)
        entries.append(tuple(plan[owner]) if owner is not None else DISABLED)
    entries.extend([DISABLED] * (padded_requests - len(entries)))
    return tuple(entries)


class ProjectionMask:
    """Own a stable-address mask per model runner across capture and replay."""

    def __init__(self, max_rows: int, device):
        import torch

        if max_rows < 1:
            raise ValueError("projection mask must have a positive capacity")
        self.rows = torch.arange(max_rows, dtype=torch.int32, device=device)
        self.active = torch.zeros(max_rows, dtype=torch.bool, device=device)

    def refresh(self, positions, query_starts, bounds) -> None:
        """Refresh from actual device spans and positions before invoking a graph."""
        import torch

        if positions.ndim != 1 or positions.numel() > self.active.numel():
            raise ValueError("invalid projection position buffer")
        if query_starts.ndim != 1 or bounds.shape != (query_starts.numel() - 1, 2):
            raise ValueError("projection bounds must align with the device request spans")

        self.active.zero_()
        if bounds.shape[0] == 0:
            return
        rows = self.rows[:positions.numel()]
        ends = query_starts[1:].contiguous()
        slots = torch.searchsorted(ends, rows, right=True).clamp_max(bounds.shape[0] - 1)
        start, end = bounds.index_select(0, slots).unbind(dim=1)
        self.active[:positions.numel()].copy_(
            (rows < ends[-1]) & (start >= 0) & (positions >= start) & (positions <= end)
        )


def sealed_prefill_bounds(requests, positions, query_starts, plan, *, first, span, packed_sizes):
    """Identify a single complete owner span in the runner's physical row order."""
    if len(positions) not in packed_sizes:
        return None
    if (not requests or len(query_starts) < len(requests) + 1 or query_starts[0] != 0
            or query_starts[-1] != len(positions) or
            any(right < left for left, right in zip(query_starts, query_starts[1:]))):
        raise ValueError("invalid sealed prefill query spans")
    bounds = projection_bounds(requests, plan, padded_requests=len(query_starts) - 1)
    visible = [(slot, limits) for slot, limits in enumerate(bounds) if limits != DISABLED]
    if not visible:
        return None
    if len(visible) != 1:
        raise ValueError("sealed prefill requires exactly one owner")
    (slot, limits), = visible
    expected = list(range(first, first + span))
    physical = query_starts[slot]
    if limits != (first, first + span - 1) or list(positions[physical:query_starts[slot + 1]]) != expected:
        raise ValueError("runner rows do not contain the complete sealed owner span")
    if any(left != right for left, right in zip(query_starts[len(requests):], query_starts[len(requests)+1:])):
        raise ValueError("sealed prefill padding cannot own scheduled rows")
    return bounds, physical

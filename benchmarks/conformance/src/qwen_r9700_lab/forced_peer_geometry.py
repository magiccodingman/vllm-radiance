"""Bind a deferred prefill probe to the scheduled focal and peer requests."""

from dataclasses import dataclass

from .diagnostic_contract import DiagnosticError
from .natural_telemetry import exact_native_id


@dataclass(frozen=True)
class ScheduledPeer:
    request: str
    first_row: int
    rows: int
    computed: int


def owned_prefill_row(scheduled, *, focal, peer, computed, focal_rows, peer_rows, position):
    """Return the focal row only for the explicitly expected mixed prefill."""
    if focal == peer or not focal or not peer or not computed <= position < computed + focal_rows:
        raise DiagnosticError("invalid forced peer capture plan")
    if len(scheduled) != 2:
        return None
    start = 0
    for slot in scheduled:
        if slot.first_row != start or slot.rows <= 0 or slot.computed < 0:
            raise DiagnosticError("invalid native scheduled row layout")
        start += slot.rows
    focal_slots = [slot for slot in scheduled if exact_native_id(slot.request, focal)]
    peer_slots = [slot for slot in scheduled if exact_native_id(slot.request, peer)]
    if len(focal_slots) != 1 or len(peer_slots) != 1 or focal_slots[0] == peer_slots[0]:
        return None
    target, companion = focal_slots[0], peer_slots[0]
    if (target.computed, target.rows, companion.rows) != (computed, focal_rows, peer_rows):
        return None
    return target.first_row + (position - computed)

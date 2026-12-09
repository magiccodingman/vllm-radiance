"""Associate an observed allocation lifetime with a physical block."""

from collections import defaultdict


def latest_allocations(events, clock_ns):
    """Return the last observed allocation sequence for each (pool, block).

    A missing entry is unobserved. Use the result only when both clocks
    are from the same host and the pool-to-cache-group mapping is known.
    Allocation order alone cannot certify a state's producing operation.
    """
    entries = sorted(events, key=lambda event: event["seq"])
    if [event["seq"] for event in entries] != list(range(len(entries))):
        raise ValueError("incomplete allocator event sequence")
    if any(event["event"] == "truncated" for event in entries):
        raise ValueError("allocator evidence truncated")
    if any(a["clock_ns"] > b["clock_ns"] for a, b in zip(entries, entries[1:])):
        raise ValueError("allocator clock moved backwards")

    allocations = defaultdict(dict)
    for event in entries:
        if event["clock_ns"] > clock_ns:
            break
        if event["event"] == "allocated":
            for block in event["blocks"]:
                allocations[event["pool"]][block] = event["seq"] + 1
    return dict(allocations)

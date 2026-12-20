"""Atomically admit two sealed diagnostic requests in a prescribed order."""
import json
from pathlib import Path
import re

from qwen_r9700_lab.natural_telemetry import exact_native_id

PLAN = Path("/width-layer-captures/ie024-paired-admission.json")


def validate_pair(owners):
    """Check the admission contract before a request can reach the scheduler."""
    if (not isinstance(owners, list) or len(owners) != 2
            or any(not isinstance(owner, str) for owner in owners)
            or len(set(owners)) != 2):
        raise ValueError("invalid diagnostic admission pair")
    if all(re.fullmatch(r"(?:ie004-[a-f0-9]{16}|ie023-[a-f0-9]{32})", owner)
           for owner in owners):
        return
    children = [re.fullmatch(r"(ie004-pair-[a-f0-9]{16})-([01])", owner) for owner in owners]
    if all(children) and children[0][1] == children[1][1] and {m[2] for m in children} == {"0", "1"}:
        return
    for marked, peer in (owners, reversed(owners)):
        match = re.fullmatch(r"ie026-mhm-(?:stock|cert|check)-([0-9]+)", marked)
        if match and peer == f"grouped-peer-{match[1]}":
            return
    raise ValueError("invalid diagnostic admission pair")


def admit(scheduler, request, stock_add):
    if not PLAN.is_file():
        return stock_add(request)
    owners = json.loads(PLAN.read_text())
    validate_pair(owners)
    matches = [owner for owner in owners if exact_native_id(request.request_id, owner)]
    if not matches:
        return stock_add(request)
    owner, = matches
    if scheduler.requests or request.resumable:
        raise ValueError("diagnostic admission requires an idle endpoint and non-streaming inputs")
    pending = getattr(scheduler, "_ie024_pending_pair", None)
    if pending is None:
        pending = scheduler._ie024_pending_pair = {}
    if owner in pending or not set(pending) <= set(owners):
        raise ValueError("duplicate or stale diagnostic admission")
    pending[owner] = request
    if len(pending) != 2:
        return None
    scheduler._ie024_pending_pair = None
    for key in owners:
        stock_add(pending[key])
    return None


def install(source):
    anchor = "    def add_request(self, request: Request) -> None:\n"
    if source.count(anchor) != 1 or "_ie024_stock_add_request" in source:
        raise ValueError("expected one unmodified diagnostic scheduler admission anchor")
    replacement = anchor + """        from paired_admission import admit
        return admit(self, request, self._ie024_stock_add_request)

    def _ie024_stock_add_request(self, request: Request) -> None:
"""
    updated = source.replace(anchor, replacement)
    compile(updated, "scheduler.py", "exec")
    return updated

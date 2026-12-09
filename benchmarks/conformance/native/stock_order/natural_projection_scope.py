"""Eager-only lab scope for real target and verifier rows."""
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")
MARKER = ROOT / "ie023-natural.json"


def ctx():
    from vllm.forward_context import get_forward_context

    return get_forward_context()


def initialize(positions):
    state = ctx()
    if hasattr(state, "ie023_natural_rows"):
        return
    state.ie023_natural_rows = ()
    if not MARKER.is_file():
        return
    from qwen_r9700_lab.natural_telemetry import exact_native_id

    plan = json.loads(MARKER.read_text())
    if not 1 <= len(plan) <= 12:
        raise ValueError("invalid bounded natural owner set")
    owned = getattr(state, "radiance_trace_requests", {})
    flat = positions.reshape(-1, positions.shape[-1])[0]
    state.ie023_natural_size = len(flat)
    slot_to_pos = flat.tolist() if owned else []
    selected = []
    evidence = []
    for slot, request in owned.items():
        for owner, bounds in plan.items():
            start, end = bounds
            if type(start) is not int or type(end) is not int or not 0 <= start <= end or end-start > 40:
                raise ValueError("invalid natural sequence span")
            if exact_native_id(request, owner):
                position = slot_to_pos[slot]
                evidence.append((owner, slot, position, start, end))
                if start <= position <= end:
                    selected.append(slot)
                break
    if len({row[0] for row in evidence}) > 2:
        raise ValueError("more than two scoped owners share an experimental forward")
    state.ie023_natural_rows = tuple(sorted(selected))
    if evidence:
        import torch

        rank = torch.distributed.get_rank()
        with (ROOT / f"ie023-natural-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps(dict(batch=len(flat), selected=len(selected), rows=evidence)), file=stream)


def selected(batch):
    state = ctx()
    indices = getattr(state, "ie023_natural_rows", ())
    if indices and (batch != state.ie023_natural_size or batch > 4352):
        raise ValueError("natural projection rows do not align with eager forward")
    return indices


def replace_rows(rows, indices, stock, candidate):
    """Avoid a discarded stock GEMM for an all-selected projection."""
    if len(indices) == len(rows):
        return candidate(rows)
    import torch

    selected_rows = torch.tensor(indices, dtype=torch.long, device=rows.device)
    output = stock()
    output.index_copy_(0, selected_rows, candidate(rows.index_select(0, selected_rows)))
    return output

"""Measure the sealed QSA owner mask against live runner metadata."""
import json
from pathlib import Path

from qwen_r9700_lab.projection_ownership import ProjectionMask, sealed_prefill_bounds
from qwen_r9700_lab.qsa_reference_bundle import PEER_GEOMETRY_PLACEMENT


ROOT = Path("/width-layer-captures")
MARKER = ROOT / "ie025-qsa-prefill-owner.json"
HOLDOUT_MARKER = ROOT / "ie025-qsa-peer-geometry.json"
PACKED = (2846, 2853)
HOLDOUT_PACKED = tuple(map(int, PEER_GEOMETRY_PLACEMENT))
FIRST, SPAN = 10880, 1424


def observe(batch, graph_mode):
    holdout = HOLDOUT_MARKER.is_file()
    marker, packed_sizes = (HOLDOUT_MARKER, HOLDOUT_PACKED) if holdout else (MARKER, PACKED)
    if (batch.num_tokens not in packed_sizes or not marker.is_file()
            or batch.num_tokens != batch.num_tokens_after_padding):
        return
    import torch

    plan = json.loads(marker.read_text())
    if len(plan) != 1:
        raise ValueError("QSA scheduler audit requires one explicit owner")
    positions, starts = batch.positions, batch.query_start_loc
    resolved = sealed_prefill_bounds(batch.req_ids, positions.tolist(), starts.tolist(), plan,
                                    first=FIRST, span=SPAN, packed_sizes=packed_sizes)
    if resolved is None:
        return
    bounds, physical = resolved
    mask = ProjectionMask(max(packed_sizes), positions.device)
    mask.refresh(positions, starts, torch.tensor(bounds, dtype=torch.int32, device=positions.device))
    active = mask.active.nonzero().flatten().tolist()
    if active != list(range(physical, physical + SPAN)):
        raise ValueError("device mask selects rows outside the sealed QSA owner")
    rank = torch.distributed.get_rank()
    receipt = dict(owner=next(iter(plan)), packed=batch.num_tokens, physical=physical,
                   owned=len(active), mode=graph_mode.name, slots=len(bounds))
    with (ROOT / f"qsa-prefill-owner-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(receipt), file=out)
    return receipt


def begin_timing(receipt):
    if receipt is None:
        return None
    import torch

    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    return receipt, start, stop


def end_timing(timing):
    if timing is None:
        return
    import torch

    receipt, start, stop = timing
    stop.record()
    stop.synchronize()
    rank = torch.distributed.get_rank()
    with (ROOT / f"qsa-prefill-timing-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(receipt, forward_ms=start.elapsed_time(stop))), file=out)

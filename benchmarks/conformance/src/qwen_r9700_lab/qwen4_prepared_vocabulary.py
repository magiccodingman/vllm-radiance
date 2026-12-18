"""Run the exact vocabulary candidate only for its sealed diagnostic history."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .diagnostic_contract import DiagnosticError, write_private
from .qwen4_forced_worker import diagnostic_batch

_scope = None
_plan = None


@contextmanager
def prepared_head_scope(batch, plan_file, history_root, evidence_root):
    global _scope, _plan
    root = Path(evidence_root)
    if not (root / "prepared-head-enabled").is_file():
        yield
        return
    forced = diagnostic_batch(batch, history_root)
    if forced is None:
        yield
        return
    rows, histories = forced
    if len(rows.request_ids) != 1 or len(histories) != 1 or _scope is not None:
        raise DiagnosticError("prepared head requires a single sealed owner")
    request, start, end = next(iter(rows.spans()))
    history = histories[request]
    positions = rows.positions[start:end]
    last_committed = len(history.prefix) + 14
    if positions and positions[0] > last_committed:
        yield
        return
    document = json.loads(Path(plan_file).read_bytes())
    if (document["history_sha256"] != history.sha256 or not 1 <= len(positions) <= 4
            or tuple(positions) != tuple(range(positions[0], positions[0] + len(positions)))):
        raise DiagnosticError("prepared head lost the sealed history or native row geometry")
    for index in range(start, end):
        history.decision(rows.positions[index], rows.consumed[index], max(history.suffix) + 1)

    _scope = dict(root=root, document=document, positions=positions, end=last_committed)
    try:
        yield
    finally:
        _scope = None
        if positions[-1] >= last_committed:
            _plan = None


def _weight_hash(weight):
    import torch

    h = hashlib.sha256()
    for start in range(0, len(weight), 4096):
        chunk = weight[start:start + 4096].detach().cpu().contiguous()
        h.update(chunk.view(torch.uint8).numpy())
    return h.hexdigest()


def maybe_project_prepared_head(hidden, weight, bias, *, head_dtype=None, quantization=None):
    global _plan
    if _scope is None:
        return None

    import torch
    import torch.distributed as dist
    from successor_vocabulary_staged import PreparedVocabularyWindow

    scope = _scope
    positions = scope["positions"]
    if (bias is not None or dist.get_world_size() != 2 or len(hidden) != len(positions)
            or head_dtype not in (None, torch.bfloat16)
            or quantization not in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")):
        raise DiagnosticError("unexpected prepared head descriptor or rank layout")
    rank = dist.get_rank()
    expected = scope["document"]["ranks"][str(rank)]
    if (_plan is None or positions[-1] >= scope["end"]) and _weight_hash(weight) != expected["weight_sha256"]:
        raise DiagnosticError("prepared head does not match the certified checkpoint shard")

    cold = _plan is None
    clock = perf_counter()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    if cold:
        _plan = PreparedVocabularyWindow(weight)
    result = _plan.run(hidden, weight)
    stop.record()
    stop.synchronize()
    checked = scope["document"]["position"] in positions
    if checked:
        index = positions.index(scope["document"]["position"])
        for tensor, field in ((hidden[index], "input_sha256"), (result[index], "reference_sha256")):
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
            if hashlib.sha256(raw).hexdigest() != expected[field]:
                raise DiagnosticError("live prepared head differs from the independent focal reference")
    write_private(scope["root"] / f"prepared-head-{positions[0]}-rank-{rank}.json", dict(
        rank=rank, positions=list(positions), first_use=cold, focal_reference_checked=checked,
        declared_bytes=_plan.declared_bytes, resident_bytes=_plan.resident_bytes,
        gpu_ms=start.elapsed_time(stop), wall_ms=(perf_counter() - clock) * 1000,
    ))
    return result

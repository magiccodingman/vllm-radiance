"""Run the exact vocabulary candidate only for its sealed diagnostic history."""

from contextlib import contextmanager
import hashlib
import json
import os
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
    if (not 1 <= len(rows.request_ids) <= 2 or len(histories) != len(rows.request_ids)
            or _scope is not None):
        raise DiagnosticError("prepared head requires one or two sealed owners")
    spans = list(rows.spans())
    if len(spans) == 1:
        request, first, stop = spans[0]
        if rows.positions[first:stop] and rows.positions[first] > len(histories[request].prefix) + 14:
            yield
            return
    document = json.loads(Path(plan_file).read_bytes())
    focal = [span for span in spans if histories[span[0]].sha256 == document["history_sha256"]]
    peers = [span for span in spans if histories[span[0]].sha256 == document.get("peer_history_sha256")]
    if len(focal) > 1 or len(peers) > 1 or len(focal) + len(peers) != len(spans):
        raise DiagnosticError("prepared head lost the sealed history or native row geometry")
    if not focal:
        yield
        return
    request, start, end = focal[0]
    history = histories[request]
    positions = rows.positions[start:end]
    last_committed = len(history.prefix) + 14
    if positions and positions[0] > last_committed:
        yield
        return
    for owner, first, stop in spans:
        native_positions = rows.positions[first:stop]
        if not 1 <= len(native_positions) <= 4 or native_positions != tuple(range(native_positions[0], native_positions[0] + len(native_positions))):
            raise DiagnosticError("prepared head lost the sealed history or native row geometry")
        sealed = histories[owner]
        for index in range(first, stop):
            sealed.decision(rows.positions[index], rows.consumed[index], max(sealed.suffix) + 1)

    _scope = dict(root=root, document=document, positions=positions, end=last_committed,
                  start=start, stop=end, total_rows=len(rows.positions),
                  peer=peers[0][1:] if peers else None)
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


def capture_mixed_head(scope, rank, hidden, weight, stock):
    import torch

    position = scope["document"]["position"]
    if position not in scope["positions"] or scope["peer"] is None:
        return stock
    weight_sha = _weight_hash(weight)
    if weight_sha != scope["document"]["ranks"][str(rank)]["weight_sha256"]:
        raise DiagnosticError("mixed vocabulary capture does not match its checkpoint shard")
    row = scope["start"] + scope["positions"].index(position)
    focal_input, local = hidden[row:row + 1].detach().cpu(), stock[row:row + 1].detach().cpu()
    fd = os.open(scope["root"] / f"mixed-head-operands-rank-{rank}.pt",
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(dict(hidden=focal_input, local=local, weight_sha256=weight_sha), stream)
    write_private(scope["root"] / f"mixed-head-capture-rank-{rank}.json", dict(
        position=position, focal_start=scope["start"], focal_positions=list(scope["positions"]),
        native_rows=scope["total_rows"],
        input_sha256=hashlib.sha256(focal_input.contiguous().view(torch.uint8).numpy()).hexdigest(),
        local_sha256=hashlib.sha256(local.contiguous().view(torch.uint8).numpy()).hexdigest(),
        weight_sha256=weight_sha,
    ))
    return stock


def maybe_project_prepared_head(hidden, weight, bias, *, head_dtype=None, quantization=None, stock_project=None):
    global _plan
    if _scope is None:
        return None

    import torch
    import torch.distributed as dist
    from successor_vocabulary_staged import PreparedVocabularyWindow

    scope = _scope
    positions = scope["positions"]
    if (bias is not None or dist.get_world_size() != 2 or len(hidden) != scope["total_rows"]
            or head_dtype not in (None, torch.bfloat16)
            or quantization not in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")):
        raise DiagnosticError("unexpected prepared head descriptor or rank layout")
    peer = scope["peer"]
    capture = (scope["root"] / "prepared-head-capture-enabled").is_file()
    if (peer is not None or capture) and stock_project is None:
        raise DiagnosticError("mixed prepared head requires the original stock projection")
    focal_hidden = hidden[scope["start"]:scope["stop"]]
    stock = stock_project() if peer is not None or capture else None
    if stock is not None and (stock.shape != (len(hidden), len(weight)) or stock.dtype != torch.bfloat16):
        raise DiagnosticError("mixed stock vocabulary projection changed layout")
    rank = dist.get_rank()
    if capture:
        return capture_mixed_head(scope, rank, hidden, weight, stock)
    expected = scope["document"]["ranks"][str(rank)]
    paired = scope["document"].get("paired_geometry")
    if paired is not None and scope["document"]["position"] in positions:
        observed = dict(focal_start=scope["start"], focal_positions=list(positions), native_rows=len(hidden))
        if peer is None or observed != paired:
            raise DiagnosticError("prepared head did not reproduce its certified mixed geometry")
    if (_plan is None or positions[-1] >= scope["end"]) and _weight_hash(weight) != expected["weight_sha256"]:
        raise DiagnosticError("prepared head does not match the certified checkpoint shard")

    cold = _plan is None
    clock = perf_counter()
    gpu_start, gpu_stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    gpu_start.record()
    if cold:
        _plan = PreparedVocabularyWindow(weight)
    result = _plan.run(focal_hidden, weight)
    gpu_stop.record()
    gpu_stop.synchronize()
    checked = scope["document"]["position"] in positions
    if checked:
        index = positions.index(scope["document"]["position"])
        for tensor, field in ((focal_hidden[index], "input_sha256"), (result[index], "reference_sha256")):
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
            if hashlib.sha256(raw).hexdigest() != expected[field]:
                raise DiagnosticError(f"live prepared head differs from the independent focal {field}")
    peer_unchanged = None
    if stock is not None:
        peer_start, peer_stop = peer
        snapshot = stock[peer_start:peer_stop].clone()
        stock[scope["start"]:scope["stop"]].copy_(result)
        peer_unchanged = torch.equal(snapshot.view(torch.uint8), stock[peer_start:peer_stop].view(torch.uint8))
        if not peer_unchanged:
            raise DiagnosticError("prepared vocabulary output modified peer-owned rows")
        result = stock
    write_private(scope["root"] / f"prepared-head-{positions[0]}-rank-{rank}.json", dict(
        rank=rank, positions=list(positions), first_use=cold, focal_reference_checked=checked,
        native_rows=scope["total_rows"], focal_start=scope["start"], peer_unchanged=peer_unchanged,
        declared_bytes=_plan.declared_bytes, resident_bytes=_plan.resident_bytes,
        gpu_ms=gpu_start.elapsed_time(gpu_stop), wall_ms=(perf_counter() - clock) * 1000,
    ))
    return result

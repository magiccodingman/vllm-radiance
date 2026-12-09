"""Hash full verifier rows for explicitly scoped natural diagnostic requests."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re

from qwen_r9700_lab.natural_telemetry import exact_native_id
from qwen_r9700_lab.qwen4_forced_worker import NativeRows

SCOPE = Path("/width-layer-captures/ie024-graph-scope.json")
DESTINATION = Path("/ie004-evidence")
RAW_SCOPE = SCOPE.with_name("ie025-full-logit-owner.json")


def capture(batch, logits, head_inputs, *, defer_commit=False):
    import torch

    if not SCOPE.is_file():
        return
    plan = json.loads(SCOPE.read_text())
    if not 1 <= len(plan) <= 12:
        raise ValueError("invalid bounded natural verifier scope")
    owner_by_request = {}
    for request in batch.req_ids:
        owners = [owner for owner in plan if exact_native_id(request, owner)]
        if len(owners) > 1:
            raise ValueError("ambiguous natural verifier ownership")
        if owners:
            owner_by_request[request] = owners[0]
    if not owner_by_request:
        return
    slots = batch.logits_indices
    row_count = len(slots)
    if (row_count > 16 or logits.ndim != 2 or head_inputs.ndim != 2
            or row_count != logits.shape[0] or row_count != head_inputs.shape[0]
            or logits.shape[1] * logits.element_size() > 2 * 1024**2):
        raise ValueError("natural verifier logit capture exceeds the row bound")
    rows = NativeRows(tuple(batch.req_ids), tuple(batch.cu_num_logits_np.tolist()),
                      tuple(batch.positions[slots].tolist()), tuple(batch.input_ids[slots].tolist()))
    rank = torch.distributed.get_rank()
    selected = []
    for request, start, end in rows.spans():
        if request not in owner_by_request:
            continue
        owner = owner_by_request[request]
        first, last = plan[owner]
        if not 0 < first <= last or last - first > 40:
            raise ValueError("invalid natural verifier span")
        selected.extend((owner, j) for j in range(start, end) if first - 1 <= rows.positions[j] <= last)
    if not selected:
        return
    raw_owner = None
    if RAW_SCOPE.is_file():
        if defer_commit:
            raise ValueError("deferred commit capture cannot save raw vectors")
        raw_owner = json.loads(RAW_SCOPE.read_text())
        if (not isinstance(raw_owner, str) or not re.fullmatch(r"ie023-[0-9a-f]{32}", raw_owner)
                or plan != {raw_owner: [8, 15]} or logits.dtype not in (torch.bfloat16, torch.float32)
                or torch.distributed.get_world_size() != 1):
            raise ValueError("unsealed full-logit capture scope")
    streams = {"head": head_inputs}
    if rank == 0:
        streams["logits"] = logits
    if defer_commit:
        selected_rows = {row: owner for owner, row in selected}
        pending = []
        for slot, (_, start, end) in enumerate(rows.spans()):
            for row in range(start, end):
                if row not in selected_rows:
                    continue
                for name, tensor in streams.items():
                    word = tensor[row].detach().contiguous().view(torch.uint8).cpu().numpy()
                    receipt = dict(owner=selected_rows[row], position=rows.positions[row],
                                   consumed=rows.consumed[row], dtype=str(tensor.dtype),
                                   sha256=sha256(word.tobytes()).hexdigest())
                    pending.append((name, rank, slot, row - start, receipt))
        return pending
    for name, tensor in streams.items():
        path = DESTINATION / f"gdn-natural-{name}-rank{rank}.jsonl"
        with path.open("a") as out:
            for owner, row in selected:
                word = tensor[row].detach().contiguous().view(torch.uint8).cpu().numpy()
                data = word.tobytes()
                receipt = dict(owner=owner, position=rows.positions[row], consumed=rows.consumed[row],
                               dtype=str(tensor.dtype), sha256=sha256(data).hexdigest())
                if name == "logits" and owner == raw_owner and 7 <= rows.positions[row] <= 14:
                    path = DESTINATION / f"gdn-logits-{owner}-{rows.positions[row]}.raw"
                    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(descriptor, "wb") as binary:
                        binary.write(data)
                    receipt["raw_bytes"] = len(data)
                print(json.dumps(receipt), file=out)


def write_committed(pending, sampler_output):
    """Publish pre-sampler fingerprints for the rows the sampler committed."""
    if not pending:
        return
    counts = sampler_output.num_sampled.tolist()
    sampled = sampler_output.sampled_token_ids.tolist()
    receipts = {}
    for name, rank, slot, offset, row in pending:
        if offset >= counts[slot]:
            continue
        path = DESTINATION / f"gdn-natural-{name}-rank{rank}.jsonl"
        receipts.setdefault(path, []).append(dict(row, emitted=sampled[slot][offset]))
    for path, rows in receipts.items():
        with path.open("a") as out:
            for row in rows:
                print(json.dumps(row), file=out)


def capture_tp2_prompt_logits(batch, logits, vocab_size, scope, destination):
    """Seal bounded full-vocabulary rows for two exact historical replay requests."""
    import torch

    if not scope.is_file() or torch.distributed.get_rank() != 0:
        return
    plan = json.loads(scope.read_text())
    if (type(plan) is not dict or len(plan) != 2 or any(
        not re.fullmatch(r"phase2-trace-resume-ab-[0-9]+-device-a-1-[01]-[0-9]+", owner)
        or type(first) is not int or not 10560 <= first <= 16384
        for owner, first in plan.items()
    )):
        raise ValueError("invalid TP2 HC logit scope")
    owner_by_request = {}
    for request in batch.req_ids:
        owners = [owner for owner in plan if exact_native_id(request, owner)]
        if len(owners) > 1:
            raise ValueError("ambiguous TP2 HC logit owner")
        if owners:
            owner_by_request[request] = owners[0]
    if not owner_by_request:
        return
    slots = batch.logits_indices
    if (torch.distributed.get_world_size() != 2
            or not 0 < len(slots) <= 16 or logits.ndim != 2 or logits.shape != (len(slots), vocab_size)
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or vocab_size * logits.element_size() > 2 * 1024**2):
        raise ValueError("unsupported TP2 HC full-logit geometry")
    rows = NativeRows(tuple(batch.req_ids), tuple(batch.cu_num_logits_np.tolist()),
                      tuple(batch.positions[slots].tolist()), tuple(batch.input_ids[slots].tolist()))
    with (destination / "hc-full-logits.jsonl").open("a") as receipts:
        for request, start, end in rows.spans():
            if request not in owner_by_request:
                continue
            owner = owner_by_request[request]
            first = plan[owner]
            for row in range(start, end):
                offset = rows.positions[row] - first
                if not 0 <= offset < 4:
                    continue
                path = destination / f"{owner}-{offset}.raw"
                data = logits[row].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(descriptor, "wb") as output:
                    output.write(data)
                print(json.dumps(dict(owner=owner, offset=offset, position=rows.positions[row],
                                      consumed=rows.consumed[row], dtype=str(logits.dtype),
                                      raw_bytes=len(data), sha256=sha256(data).hexdigest())), file=receipts)

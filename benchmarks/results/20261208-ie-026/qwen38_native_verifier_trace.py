"""Bound target verifier observation to one explicit synthetic request."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import torch


REQUEST = re.compile(r"cmpl-ie026-native-verifier-0(?:-[0-9a-f]{8})?")
MAX_CALLS = 32


def digest(value):
    return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def capture(runner, scheduler_output, input_ids, positions, selected, hidden, logits):
    ids = scheduler_output.num_scheduled_tokens
    matches = [key for key in ids if REQUEST.fullmatch(key)]
    if not matches:
        return
    if len(ids) != 1 or len(matches) != 1:
        raise ValueError("verifier observation requires exactly one synthetic request")
    step = getattr(runner, "_ie026_trace_step", 0)
    if step >= MAX_CALLS:
        return
    runner._ie026_trace_step = step + 1
    if (input_ids is None or input_ids.ndim != 1 or positions is None or positions.ndim not in (1, 2)
            or selected.ndim != 1 or hidden.shape[0] != len(selected)
            or not 0 < len(selected) <= 4):
        tensors = (input_ids, positions, selected, hidden, logits)
        shapes = [tuple(x.shape) if x is not None else None for x in tensors]
        raise ValueError(f"unsupported verifier trace descriptor: {shapes}")
    scheduled = next(iter(ids.values()))
    if int(selected.min()) < 0 or int(selected.max()) >= scheduled:
        raise ValueError("verifier requested an unscheduled token position")
    selected_positions = positions.index_select(-1, selected).reshape(-1, len(selected))
    if not torch.equal(selected_positions, selected_positions[0].expand_as(selected_positions)):
        raise ValueError("text probe has different positions across coordinate axes")
    rank = torch.distributed.get_rank()
    tokens = input_ids.index_select(0, selected).tolist()
    rows = []
    if logits is not None and logits.shape[0] != len(selected):
        raise ValueError("verifier result row count changed")
    for i, (position, token) in enumerate(zip(selected_positions[0].tolist(), tokens, strict=True)):
        record = {"position":position,"token":token,"hidden_sha256":digest(hidden[i])}
        if logits is not None:
            scores, ids = logits[i].float().topk(5)
            record.update(logits_sha256=digest(logits[i]),top_ids=ids.tolist(),top_scores=scores.tolist())
        rows.append(record)
    record = {"rank":rank,"step":step,"scheduled":next(iter(scheduler_output.num_scheduled_tokens.values())),
              "rows":rows}
    path = Path(f"/ie026-capture/rank{rank}.jsonl")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as out:
        out.write(json.dumps(record, allow_nan=False) + "\n")

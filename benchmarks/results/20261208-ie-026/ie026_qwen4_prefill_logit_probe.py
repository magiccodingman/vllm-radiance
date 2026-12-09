"""Bounded private pre-sampler capture for the installed prefill comparison."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re

REQUEST = re.compile(r"cmpl-ie026-mhm-(stock|cert)-(20[1-4])-0(?:-[0-9a-f]{8})?")
ANSWER_REQUEST = re.compile(r"cmpl-ie026-mhm-(stock|cert)-(70[4-7])-0(?:-[0-9a-f]{8})?")
PROMPT_TOKENS = {"201": 20, "202": 21, "203": 20, "204": 21}
MAX_OUTPUT = 8


def capture(batch, logits, hidden, sharded):
    answer_probe = os.getenv("RADIANCE_CERTIFIED_PREFILL_ANSWER_PROBE") == "1"
    pattern = ANSWER_REQUEST if answer_probe else REQUEST
    selected = [pattern.fullmatch(request) for request in batch.req_ids]
    if not any(selected):
        return

    import torch

    tp_size = 1 if answer_probe and os.getenv("RADIANCE_CERTIFIED_PREFILL_TP1_TILED") == "1" else 2
    if (sharded or len(selected) != 1 or len(batch.logits_indices) != 1
            or logits.ndim != 2 or hidden.ndim != 2 or len(logits) != 1 or len(hidden) != 1
            or torch.distributed.get_world_size() != tp_size):
        raise ValueError("raw score trace requires one unsharded request row on the pinned TP profile")
    rank = torch.distributed.get_rank()
    mode, request = selected[0].groups()
    index = batch.logits_indices[0]
    position = int(batch.positions[index])
    prompt_tokens = 37 if answer_probe else PROMPT_TOKENS[request]
    offset = position - prompt_tokens + 1
    if answer_probe and offset > 0:
        return
    if not 0 <= offset < MAX_OUTPUT:
        raise ValueError("raw score trace exceeded the checked prompt and generation range")
    root = Path(os.environ["RADIANCE_CERTIFIED_PREFILL_LOGITS"])
    arrays = {"head": hidden[0]}
    if rank == 0:
        arrays["logits"] = logits[0]
    for surface, value in arrays.items():
        data = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if len(data) > 2 * 1024**2:
            raise ValueError("raw score trace exceeded its per-row byte guard")
        name = f"{surface}-{rank}-{mode}-{request}-{offset}.raw"
        fd = os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        receipt = dict(surface=surface, rank=rank, arm=mode, request=request,
                       offset=offset, position=position, consumed=int(batch.input_ids[index]),
                       dtype=str(value.dtype), words=value.numel(), sha256=sha256(data).hexdigest(),
                       file=name)
        fd = os.open(root / f"rank{rank}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as out:
            print(json.dumps(receipt), file=out)

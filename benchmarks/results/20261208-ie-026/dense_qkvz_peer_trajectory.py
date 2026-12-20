"""Private, bounded observation of a single Qwen4 peer decode trajectory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import time

_counts = {0: 0, 2: 0}


def check_positions(rows, positions):
    if rows not in (1, 2, 3, 4, 128) or len(positions) not in (1, 3):
        raise ValueError("unexpected peer-only verification geometry")
    first = positions[0]
    if any(p != first for p in positions) or first != list(range(first[0], first[0] + rows)):
        raise ValueError("peer position axes or consecutive placement changed")
    if (rows == 128 and first[0] != 0) or (rows < 128 and not 127 <= first[0] <= 159):
        raise ValueError("peer logical position exceeds the frozen 128+32 request")
    return first


def capture(layer, stage, value, positions, ids, sequence_parallel):
    if (layer, stage) not in ((0, "entry"), (2, "attention-input")):
        return
    root = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    if not (root / "dense-peer-trajectory-enabled").is_file():
        return
    import torch

    rank = torch.distributed.get_rank()
    rows = value.shape[0]
    if (rank not in (0, 1) or torch.distributed.get_world_size() != 2 or sequence_parallel
            or torch.cuda.is_current_stream_capturing() or value.dtype != torch.bfloat16
            or value.ndim != 2 or value.shape[1] != (8192 if layer == 0 else 2048)
            or ids is None or ids.numel() != rows or positions.shape[-1] != rows
            or _counts[layer] >= 35):
        raise ValueError("unsupported peer trace rank, inputs or layer layout")
    logical = check_positions(rows, positions.reshape(-1, rows).cpu().tolist())
    token_ids = ids.reshape(-1).cpu().tolist()
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    hashes = [sha256(row).hexdigest() for row in raw]
    event = _counts[layer]
    rec = dict(layer=layer, stage=stage, rank=rank, event=event, rows=rows,
               positions=logical, ids=token_ids, row_hashes=hashes, time_ns=time.monotonic_ns())
    if layer == 2 and rows < 128:
        name = f"peer-trajectory-rank{rank}-event{event}.raw"
        with os.fdopen(os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(raw)
        rec["raw"] = name
    name = f"peer-trajectory-layer{layer}-rank{rank}.jsonl"
    with os.fdopen(os.open(root / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a") as out:
        print(json.dumps(rec), file=out)
    _counts[layer] += 1

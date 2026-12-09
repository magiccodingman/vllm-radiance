"""Observe one QSA query against its complete visible compressed key span."""

import hashlib
import json
import os
from pathlib import Path

_COUNT = 0
_LIMIT = 8
_LENGTHS = {2016, 2056}
_CUTOFF_ROWS = {(2056, 19): 2054, (2164, 7): 2055, (2164, 3): 2064}


def observe(prefix, prefill, q, cache, table, owners, positions, lengths,
            row_start, row_end, logits, visible, selected, budget, ratio):
    global _COUNT
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    rows = q.shape[0]
    if not root or not prefill or row_end != rows:
        return
    folder = Path(root)
    if (folder / "qsa-cutoff-enabled").is_file():
        row = next((position for (length, layer), position in _CUTOFF_ROWS.items()
                    if rows == length and f".layers.{layer}." in prefix), None)
        limit = 12
    elif (folder / "qsa-focal-enabled").is_file() and rows in _LENGTHS and ".layers.3." in prefix:
        row = rows - 1
        limit = _LIMIT
    else:
        return
    if row is None or row < row_start or _COUNT >= limit:
        return

    import torch
    import torch.distributed as dist

    local = row - row_start
    request = int(owners[row].item())
    position = int(positions[row].item())
    if request != 0 or position != row or int(lengths[request].item()) != rows:
        return
    count = int(visible[local].item())
    page_size = cache.shape[1]
    if not 0 < count <= logits.shape[1] or count > 600:
        raise ValueError("observed QSA score span is outside the diagnostic bound")
    used_pages = (count + page_size - 1) // page_size
    pages = table[request, :used_pages].to(torch.int64)
    if pages.numel() != used_pages or any(not 0 <= p < cache.shape[0] for p in pages.tolist()):
        raise ValueError("observed QSA cache mapping is invalid")
    keys = cache.index_select(0, pages).flatten(0, 1)[:count]

    def digest(tensor):
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    scores = logits[local, :count].detach().cpu()
    width = min(count, budget // ratio)
    indices = selected[local, :width].tolist()
    rank = dist.get_rank()
    record = {
        "rank": rank, "layer": prefix, "rows": rows, "position": position,
        "visible": count, "selected_width": width,
        "q_dtype": str(q.dtype), "k_dtype": str(cache.dtype),
        "q_sha256": digest(q[row]), "logical_k_sha256": digest(keys),
        "score_sha256": digest(scores), "selected_indices": indices,
        "scores": scores.tolist(),
    }
    with (folder / f"qsa-rank-{rank}-step-{_COUNT:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNT += 1

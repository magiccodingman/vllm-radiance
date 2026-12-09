"""Observe one QSA query against its complete visible compressed key span."""

import hashlib
import json
import os
from pathlib import Path

_COUNT = 0
_LIMIT = 8
_LENGTHS = {2016, 2056}


def observe(prefix, prefill, q, cache, table, owners, positions, lengths,
            row_start, row_end, logits, visible, selected, budget, ratio):
    global _COUNT
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    rows = q.shape[0]
    if (not root or not prefill or ".layers.3." not in prefix or rows not in _LENGTHS
            or row_end != rows or _COUNT >= _LIMIT
            or not (Path(root) / "qsa-focal-enabled").is_file()):
        return

    import torch
    import torch.distributed as dist

    row = rows - 1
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
    with (Path(root) / f"qsa-rank-{rank}-step-{_COUNT:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNT += 1

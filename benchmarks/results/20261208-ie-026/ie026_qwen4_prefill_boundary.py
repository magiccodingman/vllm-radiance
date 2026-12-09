"""Capture exact row fingerprints at the existing Qwen4 boundary taps."""

import hashlib
import json
import os
from pathlib import Path


POSITIONS = {
    2056: (2048, 2050, 2051, 2054, 2055),
    2164: (2048, 2050, 2051, 2055, 2064, 2163),
}
_LIMIT = 168  # Four layers, seven taps, six requests per rank.
_count = 0


def observe(layer, stage, value, positions, sequence_parallel):
    global _count
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root:
        return
    root = Path(root)
    full = (root / "qsa-full-boundary-enabled").is_file()
    if layer not in range(40 if full else 4) or not (full or (root / "qsa-early-boundary-enabled").is_file()):
        return
    rows = positions.shape[-1]
    if rows not in POSITIONS:
        return

    import torch

    coordinates = POSITIONS[rows]
    if (sequence_parallel or torch.cuda.is_current_stream_capturing()
            or value.shape[0] != rows or positions.ndim not in (1, 2)
            or value[0].numel() * value.element_size() * len(coordinates) > 512 * 1024
            or _count >= (_LIMIT * 10 if full else _LIMIT)):
        raise ValueError("invalid or oversized Qwen4 prefill boundary witness")
    index = torch.tensor(coordinates, device=value.device)
    logical = positions.reshape(-1, rows).index_select(1, index)
    if not bool((logical == index[None, :]).all().item()):
        raise ValueError("prefill boundary rows differ from expected logical positions")
    raw = value.index_select(0, index).detach().contiguous().view(torch.uint8).cpu().numpy()
    hashes = {str(pos): hashlib.sha256(row.tobytes()).hexdigest() for pos, row in zip(coordinates, raw, strict=True)}
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "rows": rows, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]), "row_sha256": hashes}
    path = root / (f"full-boundary-rank-{rank}.jsonl" if full else f"early-rank-{rank}-event-{_count:03}.json")
    with path.open("a" if full else "x") as out:
        json.dump(record, out, sort_keys=True)
        out.write("\n")
    _count += 1

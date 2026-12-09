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
    rows = positions.shape[-1]
    if not root or layer not in range(4) or rows not in POSITIONS:
        return
    root = Path(root)
    if not (root / "qsa-early-boundary-enabled").is_file():
        return

    import torch

    coordinates = POSITIONS[rows]
    if (sequence_parallel or torch.cuda.is_current_stream_capturing()
            or value.shape[0] != rows or positions.numel() != rows
            or value[0].numel() * value.element_size() * len(coordinates) > 512 * 1024
            or _count >= _LIMIT):
        raise ValueError("invalid or oversized Qwen4 prefill boundary witness")
    index = torch.tensor(coordinates, device=value.device)
    if positions.reshape(-1).index_select(0, index).tolist() != list(coordinates):
        raise ValueError("prefill boundary rows differ from expected logical positions")
    raw = value.index_select(0, index).detach().contiguous().view(torch.uint8).cpu().numpy()
    hashes = {str(pos): hashlib.sha256(row.tobytes()).hexdigest() for pos, row in zip(coordinates, raw, strict=True)}
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "rows": rows, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]), "row_sha256": hashes}
    with (root / f"early-rank-{rank}-event-{_count:03}.json").open("x") as out:
        json.dump(record, out, sort_keys=True)
    _count += 1

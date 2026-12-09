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
_decode_count = 0
DECODE_POSITIONS = (2056, 2057, 2164, 2165)


def observe(layer, stage, value, positions, sequence_parallel):
    global _count
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root:
        return
    root = Path(root)
    if positions.shape[-1] == 1 and (root / "qsa-decode-boundary-enabled").is_file():
        observe_decode(root, layer, stage, value, positions, sequence_parallel)
        return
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


def observe_decode(root, layer, stage, value, positions, sequence_parallel):
    """Hash the exact M1 decode row at the first two post-prefill positions."""
    global _decode_count
    import torch

    if layer not in range(40) or torch.cuda.is_current_stream_capturing():
        return
    coordinates = positions.reshape(-1).tolist()
    position = coordinates[0]
    if position not in DECODE_POSITIONS:
        return
    if (sequence_parallel or value.shape[0] != 1 or any(pos != position for pos in coordinates)
            or value.numel() * value.element_size() > 512 * 1024 or _decode_count >= 3360):
        raise ValueError("invalid M1 decode boundary witness")
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "position": position, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]),
              "sha256": hashlib.sha256(raw).hexdigest()}
    with (root / f"decode-boundary-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    _decode_count += 1

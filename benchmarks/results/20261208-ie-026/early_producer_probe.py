from hashlib import sha256
import json
from pathlib import Path

import torch

FIRST = {2718: 1294, 2725: 1301}
OFFSETS = (0, 1, 31, 255, 511, 1023, 1422, 1423)
BUFFERS = {}


def tap(layer, site, value, packed):
    if layer > 3 or packed not in FIRST or len(value) != packed:
        return
    if value.dtype != torch.bfloat16 or value.numel() // packed > 8192:
        raise ValueError("early producer shape exceeds the observer bound")
    stages = BUFFERS.setdefault(packed, {})
    name = (layer, site)
    if name not in stages:
        stages[name] = (value.new_empty((len(OFFSETS), *value.shape[1:])),
                        value.new_zeros((), dtype=torch.int32))
    dst, seen = stages[name]
    first = FIRST[packed]
    for i, offset in enumerate(OFFSETS):
        dst[i].copy_(value[first + offset])
    seen.add_(1)


def reset(packed):
    for _, seen in BUFFERS.get(packed, {}).values():
        seen.zero_()


def report(packed):
    stages = BUFFERS[packed]
    rank = torch.distributed.get_rank()
    rows = {}
    for (layer, site), (value, seen) in stages.items():
        if seen.item() != 1:
            raise ValueError(f"producer observer requires one hit at {layer}/{site}")
        host = value.detach().contiguous().cpu().view(torch.uint8).numpy()
        rows[f"{layer}:{site}"] = [sha256(row).hexdigest() for row in host]
    path = Path(f"/width-layer-captures/early-producers-rank{rank}.jsonl")
    with path.open("a") as stream:
        print(json.dumps(dict(packed=packed, rank=rank, offsets=OFFSETS, stages=rows)), file=stream)

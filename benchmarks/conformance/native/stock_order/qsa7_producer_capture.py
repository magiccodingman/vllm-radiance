"""Bounded capture of native layer-7 projection groups selected by logical position."""
from hashlib import sha256
import json
import os

from qsa_prefill_owner_audit import ROOT

GROUPS = (2724, 2725, 2910, 2911, 2934, 2935, 2957, 2958)
GEOMETRY = {2846: (1422, 2846), 2853: (0, 1424)}
FIRST = 10880
_BUFFERS = {}


def reset(size):
    if size in _BUFFERS:
        _BUFFERS[size][3].zero_()


def record_projection(indexer, hidden, raw_k):
    size = hidden.shape[0]
    if size not in GEOMETRY:
        return
    import torch

    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) != (size, 2048) or tuple(raw_k.shape) != (size, 128)
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or any(item.dtype != torch.bfloat16 for item in (hidden, raw_k, weight))):
        raise ValueError("unsupported layer-7 projection descriptor")
    if size not in _BUFFERS:
        # At most 1.4 MiB of retained device copies across both geometries.
        count = len(GROUPS) * 4
        _BUFFERS[size] = (hidden.new_empty((count, 2048)), raw_k.new_empty((count, 128)),
                          weight.new_empty((128, 2048)),
                          torch.zeros((), dtype=torch.int32, device=hidden.device))
    inputs, keys, weight_copy, hits = _BUFFERS[size]
    start, stop = GEOMETRY[size]
    for i, group in enumerate(GROUPS):
        first = start + group * 4 - FIRST
        if first < start or first + 4 > stop:
            raise ValueError("projection group is outside its focal segment")
        inputs[4*i:4*i+4].copy_(hidden[first:first+4])
        keys[4*i:4*i+4].copy_(raw_k[first:first+4])
    weight_copy.copy_(weight[512:])
    hits.add_(1)


def finish(scope, rank):
    import torch

    size = scope["size"]
    row = scope["logical"].index("timestamp")
    split = {2846: 1422, 2853: 1424}[size]
    bounds = (0, split, size)
    if GEOMETRY[size] != bounds[row:row+2] or scope["positions"][row] != 12303:
        raise ValueError("group capture owner does not match authentic packed history")
    inputs, keys, weight, hits = _BUFFERS[size]
    if hits.item() != 1:
        raise ValueError("layer-7 projection did not execute exactly once")
    private = {k: tensor.detach().contiguous().cpu() for k, tensor in (
        ("inputs", inputs), ("raw_k", keys), ("weight", weight),
    )}
    path = ROOT / f"qsa7-projection-{scope['owner']}-rank{rank}.pt"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        torch.save(private, out)
    hashes = {k: sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
              for k, tensor in private.items()}
    with (ROOT / f"qsa7-projection-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(scope, groups=GROUPS, hashes=hashes)), file=out)

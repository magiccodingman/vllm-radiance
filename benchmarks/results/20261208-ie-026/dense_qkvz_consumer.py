"""Read the caller's live projection tensor after the substitution hook has returned."""
from hashlib import sha256
import json


def readback(prefix, value, scope, wave):
    if scope is None or scope[-1]!=2 or not prefix.endswith(".layers.2.linear_attn"):
        return
    root, rows, _, _, start, _=scope
    if not (root/"dense-qkvz-substitution.json").exists():
        return
    import torch
    if not value.is_contiguous() or value.dtype!=torch.bfloat16 or tuple(value.shape)!=(rows,6144):
        raise ValueError("consumer layout differs")
    rank=torch.distributed.get_rank()
    before, focal, full=sha256(),sha256(),sha256()
    for lo,hi,digest in ((0,start,before),(start,rows,focal)):
        for pos in range(lo,hi,64):
            raw=value[pos:min(pos+64,hi)].detach().view(torch.uint8).cpu().numpy()
            digest.update(raw)
            full.update(raw)
    out=dict(rank=rank,wave=wave,rows=rows,start=start,peer=before.hexdigest(),
             focal=focal.hexdigest(),full=full.hexdigest())
    with (root/f"dense-qkvz-consumer-rank{rank}-wave{wave}.json").open("x") as stream:
        json.dump(out,stream)

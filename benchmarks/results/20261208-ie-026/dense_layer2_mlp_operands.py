"""Passive private full-packed capture at the native layer-two MLP HC-up boundary."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

ROWS = (2164,2164,2164,2168,2292,2292)
FLAG = "dense-layer2-mlp-hcup-operands-enabled"
WEIGHT = "bc896100e6649d5af7fed867414c9bdedcc2853210fb88fd317fafd9d584d898"
BYTES = 2 * sum(ROWS) * (256 + 8192) * 2
_wave = 0


def descriptor(value, rows, width):
    if (tuple(value.shape) != (rows,width) or tuple(value.stride()) != (width,1)
            or str(value.dtype) != "torch.bfloat16"):
        raise ValueError("unexpected HC-up native layout")


def capture(operand, output, weight, positions):
    global _wave
    root = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    if not (root/FLAG).is_file():
        return
    import torch
    from ie026_qwen4_prefill_boundary import focal_prefill_start, retain_packed_bf16
    rows = positions.shape[-1]
    if rows not in ROWS:
        return
    rank = torch.distributed.get_rank()
    if (rank not in (0,1) or torch.distributed.get_world_size() != 2 or _wave >= 6
            or rows != ROWS[_wave] or torch.cuda.is_current_stream_capturing()
            or focal_prefill_start(positions, rows) != rows-2164):
        raise ValueError("unexpected HC-up native wave")
    descriptor(operand,rows,256)
    descriptor(output,rows,8192)
    descriptor(weight,8192,256)
    if shutil.disk_usage(root).free < 1024**3 + (BYTES if _wave == 0 else rows * 8448 * 2):
        raise ValueError("HC-up capture scratch reserve insufficient")
    if _wave == 0:
        h = sha256()
        for start in range(0,8192,64):
            h.update(weight[start:start+64].detach().view(torch.uint8).cpu().numpy())
        if h.hexdigest() != WEIGHT:
            raise ValueError("loaded layer-two MLP HC-up checkpoint weight differs")
    rec = dict(rank=rank, wave=_wave,rows=rows,start=rows-2164,weight_sha256=WEIGHT)
    for stage,value,width in (("silu",operand,256),("up",output,8192)):
        rec[stage] = retain_packed_bf16(root,value,rank,_wave,stage,prefix="layer2-mlp-hcup",
                                        max_bytes=2292*width*2)
    path = root/f"layer2-mlp-hcup-rank{rank}-wave{_wave}.json"
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as f:
        json.dump(rec,f)
    _wave += 1

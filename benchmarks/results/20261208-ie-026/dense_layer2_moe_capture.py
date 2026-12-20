"""Read-only router and shared-down operands before routed weighting or reduction."""
import json
import os
from pathlib import Path
import shutil

from dense_layer2_mlp_operands import ROWS, descriptor

WEIGHTS = {
    "router": ("b3695fc351105c20736bc2c289de5430d2d90409d861e9a2a4dafa7c723bba78",)*2,
    "shared-down_proj": ("be2926a388df1c4d3f1311a560e8acceb05e5af36361e0f5c6bb560d623ed99d",
                         "517928adddc3d8146f6c58102a6ae6d74b82e56dc4f171c4e60e1012b1e11a29"),
}
BYTES=2*sum(ROWS)*2*(2048+256)*2
FLAG="dense-layer2-moe-pair-operands-enabled"


def capture(root, case, stage, rank, rows, start, operand, output, weight):
    from ie026_qwen4_prefill_boundary import mix_digest, retain_packed_bf16
    import torch
    if (case not in range(6) or rank not in (0,1) or ROWS[case]!=rows or start!=rows-2164
            or torch.distributed.get_world_size()!=2 or torch.cuda.is_current_stream_capturing()
            or any(t.device != operand.device for t in (output,weight))):
        raise ValueError("unexpected layer-two MoE capture ownership or geometry")
    k,n=(2048,256) if stage=="router" else (256,2048)
    descriptor(operand,rows,k)
    descriptor(weight,n,k)
    descriptor(output,rows,n)
    if mix_digest(weight)!=WEIGHTS[stage][rank]:
        raise ValueError("native MoE rank or loaded weight changed")
    if shutil.disk_usage(root).free < 1024**3 + (BYTES if case==0 else rows*(k+n)*2):
        raise ValueError("MoE capture scratch reserve insufficient")
    rec=dict(stage=stage,rank=rank,rows=rows,start=start,wave=case,weight=WEIGHTS[stage][rank])
    for name,value in (("input",operand),("output",output)):
        rec[name]=retain_packed_bf16(root,value,rank,case,name,prefix=f"dense-layer2-{stage}")
    name=f"dense-layer2-{stage}-rank{rank}-wave{case}.json"
    with os.fdopen(os.open(root/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as out:
        json.dump(rec,out)

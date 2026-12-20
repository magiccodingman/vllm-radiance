"""Test native full packed router and shared-down outputs against fresh CPU-certified operands."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from dense_layer2_moe_capture import ROWS, WEIGHTS
from replay_layer0_moe_projections import load_weight


def replay(root,model,receipt,rank):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    if root.name!=receipt["capture"] or receipt["reference"]!="tnz73zi5" or rank not in (0,1):
        raise ValueError("wrong CPU certification or rank")
    torch.cuda.set_device(rank)
    def digest(t):
        return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
    results={}
    for site in WEIGHTS:
        arm=receipt["sites"][site][str(rank)]
        k,n=(2048,256) if site=="router" else (256,2048)
        if (arm["rank"],arm["site"],arm["weight"],arm["words"])!=(rank,site,WEIGHTS[site][rank],2164*n):
            raise ValueError("CPU result bound to another loaded weight")
        descriptor=dict(rank=rank,stage=site,shape=[n,k],stride=[k,1],dtype="torch.bfloat16",sha256=arm["weight"])
        weight,layout=load_weight(model,descriptor,site,rank,layer=2)
        w=weight.cuda()
        waves=[]
        for wave,rows in enumerate(ROWS):
            name=f"dense-layer2-{site}-rank{rank}-case{wave}-input.raw"
            p=root/"observations"/name
            if p.is_symlink() or p.stat().st_mode & 0o077 or p.stat().st_size!=rows*k*2:
                raise ValueError("invalid packed input custody")
            x=torch.from_file(str(p),dtype=torch.bfloat16,size=rows*k).reshape(rows,k)
            expected_in,expected_out=arm["packed"][wave]
            if digest(x)!=expected_in:
                raise ValueError("raw input diverges from CPU-qualified panel")
            actual=rocm_unquantized_gemm_impl(x.cuda(),w,None)
            if actual.shape!=(rows,n) or actual.dtype!=torch.bfloat16 or digest(actual)!=expected_out:
                raise ValueError(f"{site} retained output not reproduced at rank {rank}, wave {wave}")
            waves.append(expected_out)
        results[site]=dict(rank=rank,layout=layout,packed_native_outputs=waves)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","cert"):p.add_argument(name,type=Path)
    p.add_argument("--rank",type=int,choices=(0,1),required=True)
    a=p.parse_args();print(json.dumps(replay(a.root,a.model,json.loads(a.cert.read_bytes()),a.rank),indent=2))

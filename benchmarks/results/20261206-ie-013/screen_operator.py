"""Independent BF64 oracle and real-peer invariance screen for the frozen policy."""
import json
from pathlib import Path
import sys
import torch
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant as canonical
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock
from qwen_r9700_lab.frozen_projection_replay import load_capture
from qwen_r9700_lab.linear_policy_evidence import fp64_bf16_reference, warm_gpu_median_ms
rank=int(sys.argv[1])
left,right=[load_capture(Path(f"/frames/{lane}-{rank}.pt")) for lane in ("target","width-three")]
report={}
def rel_l2(v,ref):
    return float((v.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12))
for role in ("qkv","output"):
    a,b=left[role],right[role]
    assert torch.equal(a["weight"],b["weight"])
    x,y,w=a["input"].cuda(),b["input"].cuda(),a["weight"].cuda()
    j,k=a["row"],b["row"]
    assert x.shape[0]==1418 and y.shape[0]==2834
    y[k].copy_(x[j])
    swapped=torch.cat((y[1417:],y[:1417]))
    kp=(k+1417)%2834
    shapes=[(torch.cat((x[j:j+1],y[:m-1])),0) for m in (1,2,8)]+[(x,j),(y,k),(swapped,kp)]
    ref=fp64_bf16_reference(x[j],w).cuda()
    first=canonical(x[j:j+1],w)[0].clone()
    out=[]
    for rows,owner in shapes:
        v=canonical(rows,w)[owner].clone()
        assert torch.isfinite(v).all()
        z=stock(rows,w)[owner].clone()
        out.append({"rows":len(rows),"owner":owner,"canonical_exact":torch.equal(v,first),
                    "canonical_vs_fp64_rel_l2":rel_l2(v,ref),"stock_vs_fp64_rel_l2":rel_l2(z,ref),
                    "stock_changed_values":int((v!=z).sum()),
                    "canonical_ms":warm_gpu_median_ms(lambda:canonical(rows,w)),
                    "stock_ms":warm_gpu_median_ms(lambda:stock(rows,w))})
    neg=canonical(torch.zeros_like(x[j:j+1]),w)[0]
    report[role]={"shape":list(w.shape),"comparisons":out,
                  "wrong_owner_zero_negative_equal":torch.equal(neg,first)}
print(json.dumps({"rank":rank,"roles":report},indent=2))

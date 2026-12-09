"""Certified staging for sealed live projector interventions."""
import json
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import Pipeline, same_bits
from qwen_r9700_lab.sealed_projection_rows import substitute_projection_rows


def execute(rows, weight, expected):
    m, n = len(rows), len(weight)
    if (not rows.is_cuda or not weight.is_cuda or not 0 < m <= 64 or
            rows.shape!=(m,2048) or weight.shape not in ((4608,2048),(6144,2048)) or
            expected.shape!=(m,n) or torch.cuda.is_current_stream_capturing()):
        raise ValueError("outside guarded MHM-004 serving experiment descriptor")
    plan=Pipeline(rows.contiguous(),weight.contiguous(),fallback_capacity=m*n//8)
    plan.run()
    fallback=int(plan.count)
    if fallback>plan.capacity or not torch.isfinite(plan.output).all().item():
        raise ValueError("MHM-004 certificate or exact fallback rejected live row")
    candidate=plan.output.cpu()
    if not same_bits(candidate,expected):
        raise ValueError("MHM-004 result differs from authenticated direct-rounding fixture")
    return candidate, fallback, plan.explicit_bytes()


def dispatch(inputs, output, weight, *, fixture, focal, packed, placement,
             span, max_rows, mode, site):
    scope=dict(fixture=fixture,focal=focal,packed=packed,placement=placement,span=span,max_rows=max_rows)
    if mode!="canonical":
        return substitute_projection_rows(inputs,output,weight,mode=mode,**scope)
    # Validate the untouched stock operands before running the experimental path.
    substitute_projection_rows(inputs,output,weight,mode="disabled",**scope)
    indices=torch.tensor([focal.start+i for i in fixture["offsets"]],device=inputs.device)
    value,count,allocated=execute(inputs.index_select(0,indices),weight,fixture["canonical"])
    scope["fixture"]=dict(fixture,canonical=value)
    digest=substitute_projection_rows(inputs,output,weight,mode=mode,**scope)
    rank=torch.distributed.get_rank()
    path=Path(f"/width-layer-captures/mhm-rows-rank{rank}.jsonl")
    with path.open("a") as log:
        print(json.dumps(dict(site=site,rank=rank,packed=packed,rows=len(indices),
                              fallback_requested=count,explicit_bytes=allocated,
                              canonical_sha256=digest)),file=log)
    return digest

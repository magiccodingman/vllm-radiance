"""Eager, exclusive, marked Qwen4 prefill experiment with fixed weight custody."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path
import re

import torch

from bf16_certified_digit_pipeline import Pipeline, same_bits

REQUEST=re.compile(r"cmpl-ie026-mhm-(stock|cert|check)-[0-9]+-0(?:-[0-9a-f]{8})?")
SCOPE=ContextVar("ie026_mhm004_heldout",default=None)
WEIGHTS={}
MAX_ROWS=512
WIDTHS={"main_qkv":4608,"gdn_qkvz":6144}


@lru_cache(maxsize=1)
def manifest():
    return json.loads(Path("/ie026-weights.json").read_text())


@contextmanager
def scope(batch, graph_mode):
    marked=[REQUEST.fullmatch(x) for x in batch.req_ids]
    marks=[m for m in marked if m is not None]
    if not marks:
        yield
        return
    if len(marked)!=1 or graph_mode!="NONE":
        raise ValueError("certified held-out prefill requires exclusive eager execution")
    num=batch.num_tokens
    positions=batch.positions.tolist()
    if len(positions)<num or num<1:
        raise ValueError("invalid held-out token metadata")
    if positions[0]>0:
        if num!=1:
            raise ValueError("unexpected grouped decode or second prefill in held-out experiment")
        yield
        return
    mode=marks[0][1]
    if (num>MAX_ROWS or num!=batch.num_tokens_after_padding or positions[:num]!=list(range(num))
            or (mode=="check" and num>128)):
        raise ValueError("held-out prefill geometry exceeds the declared envelope")
    token=SCOPE.set({"mode":mode,"rows":num,"request":marks[0][0],"sites":set()})
    try:
        yield
        if SCOPE.get()["sites"]!=set(WIDTHS):
            raise ValueError("marked held-out prefill missed a required projection")
    finally:
        SCOPE.reset(token)


def exact_check(inputs, weight, candidate):
    from bf16_partials_device import fused_partition_center
    from qsa_exact_operation_panel import build_partitioned_exact_projection

    for start in range(0,len(weight),2048):
        stop=min(start+2048,len(weight))
        exact,_,_=build_partitioned_exact_projection(
            weight[start:stop].contiguous(),fused_center=fused_partition_center)
        if not same_bits(exact(inputs),candidate[:,start:stop]):
            raise ValueError("authentic held-out output differs from the independent exact route")


def apply(site,inputs,stock,weight):
    state=SCOPE.get()
    if state is None:
        return stock
    rows=state["rows"]
    width=WIDTHS[site]
    if (site in state["sites"] or inputs.shape!=(rows,2048) or stock.shape!=(rows,width)
            or weight.shape!=(width,2048) or any(x.dtype!=torch.bfloat16 for x in (inputs,stock,weight))
            or not weight.is_contiguous() or not inputs.is_cuda):
        raise ValueError("unsupported live held-out descriptor")
    rank=torch.distributed.get_rank()
    if torch.distributed.get_world_size()!=2:
        raise ValueError("held-out manifest binds TP2 only")
    old=WEIGHTS.get(site)
    if old is None:
        actual=sha256(weight.detach().cpu().view(torch.uint8).numpy()).hexdigest()
        if actual!=manifest()[str(rank)][site]:
            raise ValueError("held-out loaded weight digest changed")
        WEIGHTS[site]=weight
    elif old is not weight:
        raise ValueError("held-out live weight object changed")
    state["sites"].add(site)
    report=dict(site=site,rank=rank,request=state["request"],mode=state["mode"],rows=rows)
    if state["mode"]=="stock":
        result=stock
    else:
        plan=Pipeline(inputs.contiguous(),weight,fallback_capacity=rows*width//8)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        plan.run()
        end.record()
        requested=int(plan.count)
        if requested>plan.capacity or not torch.isfinite(plan.output).all().item():
            raise ValueError("live certified output rejected before its consumer")
        result=plan.output
        if state["mode"]=="check":
            exact_check(inputs,weight,result)
        report.update(certified_ms=start.elapsed_time(end),fallback_requested=requested,
                      temporary_bytes=plan.explicit_bytes(),exact_crosscheck=state["mode"]=="check")
    with Path(f"/ie026-heldout/rank{rank}.jsonl").open("a") as log:
        print(json.dumps(report),file=log)
    return result

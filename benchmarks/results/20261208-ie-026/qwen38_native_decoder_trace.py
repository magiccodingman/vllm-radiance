"""Capture decoder seams at the earliest authenticated verifier positions."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import re

import torch

from qwen38_native_verifier_trace import REQUEST, digest

FOCAL={13,14,26}
LAYER=re.compile(r"(?:^|\.)layers\.(\d+)$")


def fingerprints(value, indices):
    if isinstance(value,(tuple,list)):
        return [fingerprints(part,indices) for part in value]
    if value is None:
        return None
    if value.ndim!=2:
        raise ValueError("decoder observer expected a token-by-hidden matrix")
    return [digest(value[i]) for i in indices]


@contextmanager
def observe(runner, scheduler_output, positions, selected, inputs_embeds):
    picked=[key for key in scheduler_output.num_scheduled_tokens if REQUEST.fullmatch(key)]
    if not picked:
        yield
        return
    if len(scheduler_output.num_scheduled_tokens)!=1 or torch.cuda.is_current_stream_capturing():
        raise ValueError("decoder observer requires one marked eager request")
    flat=positions.reshape(-1,positions.shape[-1])
    local=selected.tolist()
    step=getattr(runner,"_ie026_trace_step",0)
    bounded_holdout=os.environ.get("RADIANCE_IE026_HOLDOUT_DECODER_TRACE") == "1"
    targets=[(i,int(flat[0,i])) for i in local
             if (step < 4 if bounded_holdout else int(flat[0,i]) in FOCAL)]
    if not targets:
        yield
        return
    indices=[i for i,_ in targets]
    modules={}
    for name, module in runner.model.named_modules():
        match=LAYER.search(name)
        if match and "DecoderLayer" in type(module).__name__:
            i=int(match[1])
            if i in modules:
                raise ValueError("duplicate target decoder layer")
            modules[i]=module
    if not modules or set(modules)!=set(range(len(modules))) or len(modules)>80:
        raise ValueError("target decoder layer inventory does not bind a contiguous model")
    values={}
    def hook(index):
        def after(_mod,_args,result):
            if index in values:
                raise ValueError("target decoder invoked twice at one scheduler step")
            values[index]=fingerprints(result,indices)
        return after
    embedded=fingerprints(inputs_embeds,indices)
    with ExitStack() as stack:
        for index,module in modules.items():
            stack.callback(module.register_forward_hook(hook(index)).remove)
        yield
    if values.keys()!=modules.keys():
        raise ValueError("target decoder observer missed a layer")
    rank=torch.distributed.get_rank()
    row=dict(rank=rank,step=step,positions=[pos for _,pos in targets],embedding=embedded,layers=values)
    path=Path(f"/ie026-capture/layers-rank{rank}.jsonl")
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    with os.fdopen(fd,"a") as stream:
        stream.write(json.dumps(row,allow_nan=False)+"\n")

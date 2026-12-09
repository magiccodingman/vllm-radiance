"""Private ownership-bound numeric fingerprints for Qwen3.8 layer zero."""
from contextvars import ContextVar
from pathlib import Path
import json
import os

import torch
from qwen38_native_verifier_trace import digest

ACTIVE=ContextVar("ie026_gdn0",default=None)


def active(prefix):
    frame=ACTIVE.get()
    if frame is None or ".layers.0." not in "."+prefix:
        return None
    return frame


def rows(prefix,site,*values):
    frame=active(prefix)
    if frame is None:
        return
    if site in frame["rows"]:
        raise ValueError("duplicate numerical observation")
    result=[]
    for value in values:
        if value is None:
            result.append(None)
            continue
        if value.ndim<1 or len(value)<=max(frame["indices"]):
            raise ValueError(f"incompatible focal layout at {site}")
        result.append([digest(value[i]) for i in frame["indices"]])
    frame["rows"][site]=result


def states(prefix,site,conv,ssm,indices,accepted):
    frame=active(prefix)
    if frame is None:
        return
    if indices is None or indices.ndim not in (1,2) or not 0<indices.numel()<=4:
        raise ValueError(f"unexpected recurrent slot geometry at {site}")
    slots=[int(i) for i in indices.flatten().tolist()]
    if not all(0<=i<min(len(conv),len(ssm)) for i in slots):
        raise ValueError("native GDN state slots outside the physical pool")
    if site in frame["states"]:
        raise ValueError("duplicate GDN state capture")
    count=None if accepted is None else [int(i) for i in accepted.flatten().tolist()]
    frame["states"][site]={"conv_columns":conv.shape[-1],"accepted":count,
                           "conv_slot":digest(conv[slots[0]]),
                           "recurrent_slots":[digest(ssm[i]) for i in slots]}


def emit(frame,rank,step):
    path=Path(f"/ie026-capture/gdn0-rank{rank}.jsonl")
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    with os.fdopen(fd,"a") as log:
        print(json.dumps(dict(rank=rank,step=step,positions=frame["positions"],
                              rows=frame["rows"],states=frame["states"])),file=log)

"""Observe both rank-local native top-eight decisions for each complete packed frame."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from dense_layer2_moe_capture import ROWS
from native_layer4_routes import digest, token_slot_weights

SCOPE=ContextVar("layer2_route_capture",default=None)
MARKER="dense-layer2-native-routes-enabled"
_wave=0


@contextmanager
def route_scope(layer,positions):
    global _wave
    folder=os.environ.get("RADIANCE_GROUPED_OBSERVER_DIR")
    state=None
    if layer==2 and folder and positions is not None and positions.shape[-1] in ROWS and (Path(folder)/MARKER).is_file():
        import torch
        from ie026_qwen4_prefill_boundary import focal_prefill_start
        rows=positions.shape[-1]
        rank=torch.distributed.get_rank()
        if (_wave>=6 or rows!=ROWS[_wave] or rank not in (0,1) or torch.distributed.get_world_size()!=2
                or torch.cuda.is_current_stream_capturing() or focal_prefill_start(positions,rows)!=rows-2164):
            raise ValueError("native routing observation requires exact six-wave TP2 placement")
        state=dict(root=Path(folder),wave=_wave,rows=rows,rank=rank,seen=False)
    token=SCOPE.set(state)
    try:
        yield
        if state is not None:
            if not state["seen"]:
                raise ValueError("expected native monolithic W4A16 route missing")
            _wave+=1
    finally:
        SCOPE.reset(token)


def observed(root,rows,rank,wave,word_hash,ids,weights,on_input):
    if (type(rank) is not int or rank not in (0,1) or type(wave) is not int
            or wave not in range(len(ROWS)) or rows!=ROWS[wave] or on_input is not False
            or ids.shape!=(rows,8) or weights.shape!=(rows,8)
            or str(ids.dtype)!="int16" or str(weights.dtype)!="uint16"):
        raise ValueError("invalid route placement, weights or token-slot layout")
    cert=root/"layer2-route-projection-certificate.json"
    checksum=os.environ.get("RADIANCE_LAYER2_ROUTE_CERT_SHA256","")
    if not re.fullmatch("[0-9a-f]{64}",checksum) or cert.is_symlink() or cert.stat().st_size>65536:
        raise ValueError("unsealed native route projection certificate")
    raw=cert.read_bytes()
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError("native route projection certificate differs")
    plan=json.loads(raw)["sites"]["router"][str(rank)]
    if word_hash!=plan["packed"][wave][1] or plan["site"]!="router" or plan["rank"]!=rank:
        raise ValueError("packed native router logits differ from authenticated projection")
    stem=f"native-layer2-route-rank{rank}-wave{wave}"
    rec=dict(rank=rank,wave=wave,rows=rows,packed_logits=word_hash,weight_on_input=on_input,
             token_slots=8,peer_rows=rows-2164)
    for key,data in (("ids",ids),("weights",weights)):
        name=f"{stem}-{key}.raw"
        with os.fdopen(os.open(root/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as stream:
            stream.write(data.tobytes(order="C"))
        rec[key]=dict(file=name,sha256=digest(data),focal=digest(data[-2164:]),peer=digest(data[:-2164]))
    with os.fdopen(os.open(root/(stem+".json"),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as stream:
        json.dump(rec,stream)


def observe_native_route(logits,data,gather,scatter,*,topk,renormalize,expert_map,
                         score_mode,hash_table,on_input,scale,group_count,topk_group):
    state=SCOPE.get()
    if state is None:
        return
    import torch
    rows=state["rows"]
    if (state["seen"] or topk!=8 or renormalize is not True or expert_map is not None or score_mode is not None
            or hash_table is not None or scale!=1.0 or group_count not in (None,1) or topk_group is not None
            or logits.shape!=(rows,256) or logits.dtype!=torch.bfloat16 or data.topk_ids.shape!=(rows,8)
            or data.gate_scal.dtype!=torch.bfloat16 or (data.n_expts_tot,data.n_expts_act)!=(256,8)):
        raise ValueError("unsupported native routing semantics or duplicated invocation")
    def cpu(t):
        return t.detach().contiguous().cpu().numpy()
    ids=cpu(data.topk_ids)
    weights=token_slot_weights(ids,cpu(data.gate_scal.view(torch.uint16)),cpu(gather),cpu(scatter),cpu(data.expt_hist))
    observed(state["root"],rows,state["rank"],state["wave"],digest(cpu(logits.view(torch.uint16))),ids,weights,on_input)
    state["seen"]=True

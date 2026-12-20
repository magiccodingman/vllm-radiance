"""One-factor layer-2 shared-down diagnostic, between the native rank-local linear and sigmoid gate."""
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path

from dense_layer2_moe_capture import ROWS, WEIGHTS

CERT_SHA="ef47f724f9756253583d112af217e27adcd64fcb77e420c5fdd2954fd9864b37"
SITE="shared-down_proj"
PENDING=ContextVar("layer2_shared_down_readback",default=None)
_wave=0


def controls(plan,rank,wave,rows,start,mode,receipt):
    if (rank not in (0,1) or wave not in range(6) or rows!=ROWS[wave] or start!=rows-2164
            or mode not in ("noop","apply") or plan["rank"]!=rank or plan["site"]!=SITE
            or not plan["matched_focal_operand"] or plan["weight"]!=WEIGHTS[SITE][rank]
            or receipt!=[plan["weight"],*plan["packed"][wave]]):
        raise ValueError("unexpected shared-down source or correction scope")
    return mode=="apply" and wave!=3


def parts(t,start):
    from ie026_qwen4_prefill_boundary import mix_digest
    return mix_digest(t),mix_digest(t[start:]),mix_digest(t[:start])


def observe_projection(root,case,rank,rows,start,module,operand,result):
    import torch
    from ie026_qwen4_prefill_boundary import mix_digest
    from dense_layer2_mlp_operands import descriptor
    mode=os.environ.get("RADIANCE_LAYER2_SHARED_REFERENCE")
    if mode is None:
        return
    if (PENDING.get() is not None or case!=_wave or module.reduce_results is not False
            or module.tp_size!=2 or torch.distributed.get_rank()!=rank or torch.distributed.get_world_size()!=2
            or torch.cuda.is_current_stream_capturing() or not result.is_cuda
            or operand.device!=result.device or module.weight.device!=result.device):
        raise ValueError("shared-down correction must precede all-reduce on the sealed TP2 rank")
    descriptor(operand,rows,256)
    descriptor(module.weight,2048,256)
    descriptor(result,rows,2048)
    directory=Path(os.environ["RADIANCE_LAYER2_SHARED_REFERENCE_DIR"])
    cert=(directory/"certificate.json").read_bytes()
    if sha256(cert).hexdigest()!=CERT_SHA:
        raise ValueError("wrong shared-down certificate")
    plan=json.loads(cert)["sites"][SITE][str(rank)]
    stock,stock_focal,peer=parts(result,start)
    original=[mix_digest(module.weight),mix_digest(operand),stock]
    apply=controls(plan,rank,case,rows,start,mode,original)
    canonical=plan["solo"]["sha256"]
    if case!=3:
        path=directory/f"shared-down-rank{rank}.raw"
        if path.is_symlink() or path.stat().st_size!=2164*2048*2 or path.stat().st_mode & 0o077:
            raise ValueError("unsealed shared-down reference")
        ref=torch.from_file(str(path),dtype=torch.bfloat16,size=2164*2048).reshape(2164,2048)
        if mix_digest(ref)!=canonical or mix_digest(operand[start:])!=plan["focal_inputs"][0]:
            raise ValueError("incorrect shared-down reference or focal input")
        if apply:
            result[start:].copy_(ref)
    PENDING.set(dict(root=root,module=module,address=result.data_ptr(),rank=rank,case=case,rows=rows,
                     start=start,mode=mode,stock=stock,expected_focal=canonical if apply else stock_focal,
                     expected_peer=peer,apply=apply))


def before_gate(module,result):
    pending=PENDING.get()
    if pending is None:
        return
    if module is not pending["module"] or result.data_ptr()!=pending["address"] or "consumed" in pending:
        raise ValueError("unexpected shared-down gate consumer")
    full,focal,peer=parts(result,pending["start"])
    if focal!=pending["expected_focal"] or peer!=pending["expected_peer"] or (not pending["apply"] and full!=pending["stock"]):
        raise ValueError("local shared-down result differs before gate multiply")
    pending["consumed"]=full


def after_gate(module,result):
    global _wave
    pending=PENDING.get()
    if pending is None:
        return
    if module is not pending["module"] or "consumed" not in pending or result.shape!=(pending["rows"],2048):
        raise ValueError("missing shared-down gate input or invalid product")
    out=parts(result,pending["start"])
    rec={k:v for k,v in pending.items() if k not in ("root","module","address")}
    rec["gated_full"],rec["gated_focal"],rec["gated_peer"]=out
    path=pending["root"]/f"shared-down-consumer-rank{rec['rank']}-wave{rec['case']}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as handle:
        json.dump(rec,handle)
    PENDING.set(None)
    _wave+=1

"""Sealed six-wave layer-two MLP HC-up substitution and consumer input readback."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

from dense_layer2_mlp_operands import ROWS, WEIGHT, descriptor

ENV = "RADIANCE_DIAGNOSTIC_LAYER2_MLP_HC_UP"
CERT = "f2c3d4de98cd0be78c4220166b4dfd2d7ef8eaf4b9d9d5b16c19002ac58d6464"
STOCK = {
    2164: (sha256(b"").hexdigest(),"8b1b5277771facee101352d5e6e7e89c1ca7e2cf45061db838c41512d146fecb"),
    2168: ("5d69f62bdb30a9cb68361965c5861164f1bc165e665d7a122232e99c984f9c7d",
           "195802d46c95d9a0f8d4ad5d8e906c481c73be63be6994d311aa37463d2d27cb"),
    2292: ("c7eb20126c3f279bd6c6b7725e47e3c66afc1bea944162052810fcf5fbe93d6e",
           "2c901330f4a4a3dbe9d6971fa5c09c373ad8aa01aa810c5c148e92c79eaea46a"),
}
_wave = 0
_pending = None


@lru_cache(maxsize=1)
def certificate():
    path = Path(__file__).with_name("a12-dense-layer2-mlp-certificate.json")
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("invalid MLP certificate path")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != CERT:
        raise ValueError("uncertified MLP live plan")
    return json.loads(raw)


def check_parts(mode, rows, peer, focal, full, stock, canonical):
    if mode not in ("apply","noop") or rows not in STOCK:
        raise ValueError("unapproved HC-up mode or rows")
    before = mode == "noop" or rows == 2168
    expected = STOCK[rows][1] if before else canonical
    if peer != STOCK[rows][0] or focal != expected or (before and full != stock):
        raise ValueError("peer, focal or stock packed output differs")


def intervene(operand, gate, weight, positions):
    global _pending
    mode=os.getenv(ENV)
    if not mode or operand.shape[0] not in ROWS:
        return
    import torch
    from hc_up_dense_live import apply_focal, guard_prefix
    from ie026_qwen4_prefill_boundary import focal_prefill_start, mix_digest
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range
    from replay_qwen4_attention_hc_up import partitioned_hc_up

    root=Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    guard_prefix(root)
    rank=torch.distributed.get_rank()
    rows=operand.shape[0]
    start=rows-2164
    if (mode not in ("noop","apply") or _pending is not None or _wave >= 6 or rows != ROWS[_wave]
            or rank not in (0,1) or torch.distributed.get_world_size()!=2
            or torch.cuda.is_current_stream_capturing() or positions.shape[-1]!=rows
            or torch.cuda.get_device_properties(operand.device).gcnArchName.split(":")[0]!="gfx1201"
            or any(t.device!=operand.device for t in (gate,weight,positions))
            or focal_prefill_start(positions,rows)!=start):
        raise ValueError("unexpected HC-up live descriptor")
    descriptor(operand,rows,256)
    descriptor(gate,rows,8192)
    descriptor(weight,8192,256)
    cert=certificate()
    full_input,stock=cert["packed_inputs_and_outputs"][rank][_wave]
    if mix_digest(operand)!=full_input or mix_digest(weight)!=WEIGHT:
        raise ValueError("wrong native input or weight")
    def peer():
        return mix_digest(gate[:start]) if start else sha256(b"").hexdigest()
    check_parts("noop",rows,peer(),mix_digest(gate[start:]),mix_digest(gate),stock,cert["canonical"])
    if rows!=2168:
        focal=operand[start:]
        if mix_digest(focal)!=cert["focal_input"] or torch.cuda.mem_get_info(operand.device)[0]<512*1024**2:
            raise ValueError("focal operand or device reserve differs")
        validate_bf16_certificate_range(focal.detach().cpu())
        validate_bf16_certificate_range(weight.detach().cpu())
        project=partitioned_hc_up(weight,weight.device)
        proposed=project(focal,weight)
        descriptor(proposed,2164,8192)
        if proposed.device != gate.device:
            raise ValueError("candidate device differs")
        apply_focal(gate[start:],proposed,"candidate" if mode=="apply" else "noop",mix_digest,cert["canonical"])
    _pending=(rank,_wave,rows,start,mode,stock,gate.data_ptr())


def consume(operation, xn, gate, count, positions):
    global _wave,_pending
    if not os.getenv(ENV) or gate.shape[0] not in ROWS:
        return operation(xn,gate,count)
    from ie026_qwen4_prefill_boundary import mix_digest, focal_prefill_start
    if _pending is None:
        raise ValueError("missing HC-up producer")
    rank,wave,rows,start,mode,stock,address=_pending
    descriptor(gate,rows,8192)
    if address!=gate.data_ptr() or focal_prefill_start(positions,rows)!=start or mode!=os.environ[ENV]:
        raise ValueError("consumer did not receive the sealed producer buffer")
    full=mix_digest(gate)
    peer=mix_digest(gate[:start]) if start else sha256(b"").hexdigest()
    focal=mix_digest(gate[start:])
    check_parts(mode,rows,peer,focal,full,stock,certificate()["canonical"])
    out=operation(xn,gate,count)
    path=Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])/f"layer2-mlp-hcup-consumer-rank{rank}-wave{wave}.json"
    with path.open("x") as f:
        json.dump(dict(rank=rank,wave=wave,rows=rows,start=start,mode=mode,stock=stock,peer=peer,
                       focal=focal,full=full,bypass=rows==2168),f)
    _wave+=1
    _pending=None
    return out

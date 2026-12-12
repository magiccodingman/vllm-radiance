"""Run native packed controls before verifying canonical focal HC-up on the current capture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from dense_layer2_mlp_operands import ROWS, WEIGHT
from replay_qwen4_attention_hc_up import load_weight, partitioned_hc_up


def replay(capture, model, certificate, rank):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range
    def digest(t):
        return sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()
    if (certificate["capture"] != capture.name or certificate["weight"] != WEIGHT
            or certificate["words"] != 2164 * 8192):
        raise ValueError("incompatible independent CPU certificate")
    cpu=load_weight(model,"layer2-mlp")
    if digest(cpu) != WEIGHT:
        raise ValueError("wrong loaded weight")
    torch.cuda.set_device(rank)
    validate_bf16_certificate_range(cpu)
    w=cpu.cuda()
    def read(wave):
        rows=ROWS[wave]
        path=capture/"observations"/f"layer2-mlp-hcup-rank{rank}-case{wave}-silu.raw"
        if path.is_symlink() or path.stat().st_size != rows * 256 * 2 or path.stat().st_mode & 0o077:
            raise ValueError("raw packed input layout or custody mismatch")
        x=torch.from_file(str(path),size=rows*256,dtype=torch.bfloat16).reshape(rows,256)
        expected=certificate["packed_inputs_and_outputs"][rank][wave]
        if digest(x)!=expected[0]:
            raise ValueError("raw input differs from authenticated capture")
        return x,expected[1]
    native=[]
    for wave in range(6):
        x,stock=read(wave)
        z=rocm_unquantized_gemm_impl(x.cuda(),w,None)
        actual=digest(z)
        if actual!=stock:
            raise ValueError(f"native replay differs at rank {rank} wave {wave}")
        native.append(actual)
    project=partitioned_hc_up(w,w.device)
    canonical=[]
    for wave in (0,4):
        x,_=read(wave)
        focal=x[-2164:]
        if digest(focal)!=certificate["focal_input"]:
            raise ValueError("candidate focal input differs from independent reference")
        validate_bf16_certificate_range(focal)
        if torch.cuda.mem_get_info()[0]<512*1024**2:
            raise ValueError("insufficient free device memory")
        actual=digest(project(focal.cuda(),w))
        if actual!=certificate["canonical"]:
            raise ValueError(f"candidate differs from reference at rank {rank} wave {wave}")
        canonical.append(actual)
    return dict(rank=rank,native_full=native,canonical_focal=canonical)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","model","certificate"):
        p.add_argument(name,type=Path)
    p.add_argument("--rank",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    print(json.dumps(replay(a.capture,a.model,json.loads(a.certificate.read_bytes()),a.rank),indent=2))

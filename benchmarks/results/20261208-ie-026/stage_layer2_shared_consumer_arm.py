"""Retain the qualified native-route arm while varying only shared-down pre-gate reference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from stage_dense_layer2_native_routes import prepare
from stage_dense_layer2_shared_reference import stage


def stage_arm(base, certificate, experts, route, prepared, mode):
    if mode not in ("noop","apply"):
        raise ValueError("unknown one-factor intervention")
    fidelity=json.loads((route/"route-fidelity.json").read_bytes())
    if fidelity["route"]!=route.name or fidelity["projection"]!=base.name or fidelity["matched_projection_frames"]!=48:
        raise ValueError("missing authenticated route predecessor")
    root=prepare(base,certificate,experts)
    managed={}
    for entry in (root/"target/inputs.sha256").read_text().splitlines():
        h,p=entry.split(None,1); managed[Path(p)]=h
    # Both sources are checked by the same sealed transformation used to prepare the rank references.
    observer=root/"ie026_qwen4_prefill_boundary.py"
    new=root/"hooks/shared-down-consumer"
    stage(observer,prepared/"stock-qwen3_moe.py",new)
    for name in ("qwen3_moe.py","ie026_qwen4_prefill_boundary.py"):
        if (new/name).read_bytes()!=(prepared/"staged"/name).read_bytes():
            raise ValueError("compiled shared-down stage differs")
    shutil.copy2(new/observer.name,observer)
    helper=root/"gate/dense_layer2_shared_reference.py"
    shutil.copy2(Path(__file__).parent/helper.name,helper)
    compose=root/"target/compose.yml"
    text=compose.read_text()
    needle=next(line for line in text.splitlines() if "gate/native_layer2_routes.py:" in line)
    shared=prepared/"reference"
    if text.count(needle)!=1 or text.count("    environment:\n")!=1:
        raise ValueError("unexpected qualified compose layout")
    text=text.replace(needle,"\n".join((needle,
        f"      - {new/'qwen3_moe.py'}:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/qwen3_moe.py:ro",
        f"      - {helper}:/usr/local/lib/python3.14/dist-packages/{helper.name}:ro",
        f"      - {shared}:/radiance-shared-down-reference:ro")))
    text=text.replace("    environment:\n",f"    environment:\n      RADIANCE_LAYER2_SHARED_REFERENCE: {mode}\n      RADIANCE_LAYER2_SHARED_REFERENCE_DIR: /radiance-shared-down-reference\n")
    compose.write_text(text)
    for path in (compose,observer,new/"qwen3_moe.py",helper):
        managed[path]=sha256(path.read_bytes()).hexdigest()
    reference=json.loads(certificate.read_bytes())
    managed[shared/"certificate.json"]=sha256(certificate.read_bytes()).hexdigest()
    for rank in (0,1):
        managed[shared/f"shared-down-rank{rank}.raw"]=reference["sites"]["shared-down_proj"][str(rank)]["solo"]["sha256"]
    (root/"target/inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in managed.items()))
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","certificate","experts","route","prepared"):
        p.add_argument(name,type=Path)
    p.add_argument("--mode",choices=("noop","apply"),required=True)
    a=p.parse_args();print(stage_arm(a.base,a.certificate,a.experts,a.route,a.prepared,a.mode))

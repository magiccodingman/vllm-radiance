"""Prepare a fresh passive routing observation from the authenticated joint projection capture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

from stage_native_layer4_routes import stage


def prepare(base, certificate, experts):
    if base.name != "ie026-a12-layer2-moe-pair-yu3qzabz":
        raise ValueError("wrong projection capture")
    evidence = json.loads((base / "capture-fidelity.json").read_bytes())
    cert = json.loads(certificate.read_bytes())
    if (evidence["run"] != base.name or evidence["full_wires"] != 6
            or evidence["native_frames"] != 48 or cert["capture"] != base.name):
        raise ValueError("uncertified predecessor")
    root = Path(tempfile.mkdtemp(prefix="ie026-a12-layer2-native-route-",dir=base.parent))
    for path in [base/"run.sh", *base.glob("*.py")]:
        shutil.copy2(path,root/path.name)
    for name in ("hooks","gate","target","shadow-helpers","installed-custody"):
        shutil.copytree(base/name,root/name)
    obs = root/"observations"
    obs.mkdir()
    obs.chmod(0o777)
    for plan in (base/"observations").glob("*-plan-rank-*.json"):
        shutil.copy2(plan,obs/plan.name)
    managed = {}
    for row in (base/"target/inputs.sha256").read_text().splitlines():
        gold,filename = row.split(None,1)
        path = Path(filename)
        if sha256(path.read_bytes()).hexdigest() != gold:
            raise ValueError(f"predecessor source drift: {path.name}")
        dest = root/path.relative_to(base) if path.is_relative_to(base) else path
        managed[dest] = gold
    model = root/"hooks/qwen3_next.py"
    kernel = root/"hooks/aiter_mxfp4_w4a16_moe.py"
    shutil.copy2(experts,kernel)
    stage(model,kernel,layer=2)
    supplied = {}
    for module in ("native_layer2_routes.py","native_layer4_routes.py"):
        dest = root/"gate"/module
        shutil.copy2(Path(__file__).parent/module,dest)
        supplied[dest] = "/usr/local/lib/python3.14/dist-packages/"+module
    supplied[kernel] = "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/"+kernel.name
    ref = obs/"layer2-route-projection-certificate.json"
    shutil.copy2(certificate,ref)
    new_hash = sha256(ref.read_bytes()).hexdigest()
    compose = root/"target/compose.yml"
    text = compose.read_text().replace(str(base),str(root)).replace(base.name,root.name)
    anchor = next(line for line in text.splitlines() if "gate/dense_layer2_moe_capture.py:" in line)
    if text.count(anchor) != 1 or text.count("    environment:\n") != 1:
        raise ValueError("unexpected compose layout")
    text = text.replace(anchor, "\n".join([anchor, *(f"      - {p}:{dst}:ro" for p,dst in supplied.items())]))
    compose.write_text(text.replace("    environment:\n", f'    environment:\n      RADIANCE_LAYER2_ROUTE_CERT_SHA256: "{new_hash}"\n'))
    runner = root/"run.sh"
    text = runner.read_text().replace(base.name,root.name)
    anchor = 'touch "$r/observations/dense-layer2-moe-pair-operands-enabled"'
    if text.count(anchor) != 1:
        raise ValueError("unexpected runner gate")
    runner.write_text(text.replace(anchor, anchor+'\ntouch "$r/observations/dense-layer2-native-routes-enabled"'))
    for path in (runner,compose,model,ref,*supplied):
        managed[path] = None
    lines = []
    for path,gold in managed.items():
        actual = sha256(path.read_bytes()).hexdigest()
        if gold is not None and actual != gold:
            raise ValueError(f"unchanged staged input differs: {path.name}")
        lines.append(f"{actual}  {path}")
    (root/"target/inputs.sha256").write_text("\n".join(lines)+"\n")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base","certificate","experts"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    print(prepare(args.base,args.certificate,args.experts))

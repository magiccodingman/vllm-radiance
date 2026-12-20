"""Clone the immutable MV5BUXLd runner into one new isolated, unlaunched diagnostic arm."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

from stage_dense_qkvz_substitution import stage

BASE="ie026-a12-dense-layer2-qkvz-pair-MV5BUXLd"
CANONICAL=["665e7f2ee621fbd4babedc31d1da9fcfb1232126ce9a2d5731b1714f8eb6f858",
           "2501af9fb1517ada04bf857e58c7dd68ac1d937586eb65a52edd0e71152e7814"]


def replace(source,old,new):
    if source.count(old)!=1:
        raise ValueError(f"staging anchor count {source.count(old)}")
    return source.replace(old,new)


def stage_arm(base,mode,helpers):
    if base.name!=BASE or not json.loads((base/"strict-disposition.json").read_bytes())["eligible_for_offline_replay"]:
        raise ValueError("unqualified origin")
    root=Path(tempfile.mkdtemp(prefix=f"ie026-a12-dense-qkvz-{mode}-",dir=base.parent))
    files=[base/"run.sh",*base.glob("*.py")]
    for path in files:
        shutil.copy2(path,root/path.name)
    for name in ("hooks","gate","shadow-helpers","target","installed-custody"):
        shutil.copytree(base/name,root/name)
    obs=root/"observations"
    obs.mkdir()
    obs.chmod(0o777)
    for path in (base/"observations").glob("*-plan-rank-*.json"):
        shutil.copy2(path,obs/path.name)
    managed={}
    for line in (base/"target/inputs.sha256").read_text().splitlines():
        expected,raw=line.split(None,1)
        src=Path(raw)
        if sha256(src.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"frozen source drift: {src.name}")
        dst=root/src.relative_to(base) if src.is_relative_to(base) else src
        managed[dst]=expected
    modules=("dense_qkvz_substitution.py","dense_qkvz_consumer.py")
    for name in modules:
        dest=root/"gate"/name
        shutil.copy2(helpers/name,dest)
        managed[dest]=None
    hook=root/"hooks/gdn.py"
    text=stage(hook.read_text())
    for var,indent in (("projected_states_qkvz",12),("mixed_qkvz",8)):
        anchor=f"dense_qkvz_apply(self.prefix, hidden_states, {var}, self.in_proj_qkvz.weight, _gdn_scope, _layer2_gdn_operand_case - 1)"
        text=replace(text,anchor,anchor+"\n"+" "*indent+"from dense_qkvz_consumer import readback\n"+" "*indent+
                     f"readback(self.prefix, {var}, _gdn_scope, _layer2_gdn_operand_case - 1)")
    compile(text,str(hook),"exec")
    hook.write_text(text)
    compose=root/"target/compose.yml"
    text=compose.read_text().replace(str(base),str(root)).replace(base.name,root.name)
    anchor=next(x for x in text.splitlines() if "gate/dense_qkvz_scheduler_admission.py:" in x)
    compose.write_text(replace(text,anchor,"\n".join([anchor]+[anchor.replace("dense_qkvz_scheduler_admission.py",name) for name in modules])))
    runner=root/"run.sh"
    text=runner.read_text().replace(base.name,root.name)
    arm='''python3 - "$r/observations/dense-qkvz-substitution.json" <<'ARM'
import json,sys,time
with open(sys.argv[1],"x") as stream:
    json.dump(dict(mode=MODE,reference=REFERENCE,expires_unix=int(time.time())+1200),stream)
ARM'''
    text=replace(text,'mkdir "$r/solo" "$r/grouped"',arm.replace("MODE",repr(mode)).replace("REFERENCE",repr(CANONICAL))+'\nmkdir "$r/solo" "$r/grouped"')
    runner.write_text(text)
    for path in (hook,compose,runner):
        managed[path]=None
    rows=[]
    for path,expected in managed.items():
        got=sha256(path.read_bytes()).hexdigest()
        if expected is not None and got!=expected:
            raise ValueError(f"unchanged staged input drift: {path.name}")
        rows.append(f"{got}  {path}")
    (root/"target/inputs.sha256").write_text("\n".join(rows)+"\n")
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base",type=Path)
    p.add_argument("mode",choices=("noop","apply"));a=p.parse_args()
    print(stage_arm(a.base,a.mode,Path(__file__).resolve().parent))

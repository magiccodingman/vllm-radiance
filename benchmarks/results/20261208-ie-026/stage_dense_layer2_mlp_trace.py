"""Stage historical full-history observers on the sealed dense QKVZ candidate."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile


def read(path, digest):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(f"frozen source differs: {path}")
    return data.decode()


def function(source, name):
    node,=[x for x in ast.parse(source).body if getattr(x,"name","")==name]
    return ast.get_source_segment(source,node)


def swap(source, old, new):
    if source.count(old)!=1:
        raise ValueError(f"anchor count {source.count(old)}: {old[:70]}")
    return source.replace(old,new)


def stage(base, history):
    if base.name!="ie026-a12-dense-qkvz-apply-3tofk4tq" or history.name!="ie026-a12-layer2-mlp-family-QIHprY3D":
        raise ValueError("unexpected reference")
    r=Path(tempfile.mkdtemp(prefix="ie026-a12-dense-layer2-mlp-trace-",dir=base.parent))
    for p in [base/"run.sh",*base.glob("*.py")]:
        shutil.copy2(p,r/p.name)
    for name in ("hooks","gate","shadow-helpers","target","installed-custody"):
        shutil.copytree(base/name,r/name)
    obs=r/"observations";obs.mkdir();obs.chmod(0o777)
    for p in (base/"observations").glob("*-plan-rank-*.json"):
        shutil.copy2(p,obs/p.name)
    p=r/"hooks/model.py"
    old=read(history/"hooks/model.py","6dbfb2b6299f096c7ff03a41b2d7b10ecd82fbf44a969c4cbae21dd450101bba")
    new=read(p,"1f956dfbaf322391791e4d3c189af8fcc3cc5df5ac8ad56ee71130c9c76e23ed")
    start="        full_num_tokens = positions.shape[-1]"
    stop="        block_output = None"
    record=new[new.index(start):new.index(stop,new.index(start))]
    old=swap(old,start+"\n",record)
    entry='            observe_attention_family("entry", attn_out, positions, layer=2, site="mlp")'
    old=swap(old,entry,entry+'''
            observe_attention_family("hc-residual", hidden_states, positions, layer=2, site="mlp")
            observe_attention_family("hc-injection", injection, positions, layer=2, site="mlp")''')
    p.write_text(old)
    p=r/"ie026_qwen4_prefill_boundary.py"
    old=read(history/p.name,"bf53b4bd8b37573c895b564b526788f1d52e680951f0f8e9ba241f5de04d024f")
    new=read(p,"5e91676bfb41b5449493fd01052bdf0fff0091ed2e3bf77483b27b4fd854b4c8")
    for name in ("observe_attention_family","observe_mlp_mix_history","moe_history_trace"):
        new=swap(new,function(new,name),function(old,name))
    p.write_text(swap(new,"_moe_history_count = {0: 0, 1: 0}","_moe_history_count = dict.fromkeys((0, 1, 2), 0)"))
    p=r/"hooks/hyperconnection-dense.py"
    text=read(p,"84e9d37b1fe348bce67f0cf3ab0de678f25451710ca7500746dbdcb304aac559")
    text=swap(text,"*, mlp_history_positions=None, mlp_history_layer=0,",
                  '*, mlp_history_positions=None, mlp_history_layer=0, history_site="attention",')
    call="mlp_history_positions, layer=mlp_history_layer)"
    if text.count(call)!=7:
        raise ValueError("unexpected historical HC observer coverage")
    text=text.replace(call,'mlp_history_positions, layer=mlp_history_layer, site=history_site)')
    p.write_text(swap(text,"if mlp_history_layer == 2:",'if mlp_history_layer == 2 and history_site == "attention":'))
    for p in (r/"ie026_qwen4_prefill_boundary.py",r/"hooks/model.py",r/"hooks/hyperconnection-dense.py"):
        compile(p.read_text(),str(p),"exec")
    p=r/"target/compose.yml";p.write_text(p.read_text().replace(base.name,r.name))
    p=r/"run.sh";salt='touch "$r/observations/qsa-attention-family-enabled"'
    p.write_text(swap(p.read_text().replace(base.name,r.name),salt,salt+'\ntouch "$r/observations/qsa-mlp-family-enabled" "$r/observations/qsa-layer2-moe-history-enabled"'))
    allowed={"hooks/model.py","hooks/hyperconnection-dense.py","ie026_qwen4_prefill_boundary.py","target/compose.yml","run.sh"}
    manifest=[]
    for row in (base/"target/inputs.sha256").read_text().splitlines():
        digest,s=row.split(None,1);src=Path(s)
        if sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"prior manifest differs for {src}")
        dst=r/src.relative_to(base) if src.is_relative_to(base) else src
        now=sha256(dst.read_bytes()).hexdigest()
        if now!=digest and str(dst.relative_to(r)) not in allowed:
            raise ValueError(f"unreviewed modification {dst}")
        manifest.append(f"{now}  {dst}")
    (r/"target/inputs.sha256").write_text("\n".join(manifest)+"\n")
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base",type=Path);p.add_argument("history",type=Path)
    a=p.parse_args();print(stage(a.base,a.history))

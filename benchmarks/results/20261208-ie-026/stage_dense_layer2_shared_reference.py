"""Pin source hooks to the live capture and to the installed shared-expert consumer."""
import argparse
from hashlib import sha256
from pathlib import Path


def compose(path,expected,needle,replacement):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected or raw.decode().count(needle)!=1:
        raise ValueError("shared-down source drift or ambiguous boundary")
    text=raw.decode().replace(needle,replacement)
    compile(text,str(path),"exec")
    return text


def stage(observer,consumer,out):
    anchor="                tap(stage, linear)\n                if substitute:"
    first=compose(observer,"68f0f0f775660139d6873d68ebc7bcb0747ef6cc0ce93077d4ad2e93c1731bb8",anchor,
        """                tap(stage, linear)
                if layer==2 and stage=="shared-down_proj" and os.environ.get("RADIANCE_LAYER2_SHARED_REFERENCE"):
                    if capture or intervene or not (root/"dense-layer2-moe-pair-operands-enabled").is_file():
                        raise ValueError("one-factor correction requires passive joint capture")
                    from dense_layer2_shared_reference import observe_projection
                    observe_projection(root,case,rank,rows,start,module,native_input,linear)
                if substitute:""")
    anchor="            out = F.sigmoid(self.expert_gate(x)[0]) * out"
    second=compose(consumer,"706dd71ad1fa5775b249492c90373408d9a3ffa2cb0944faaf2b07446fd3fc13",anchor,
        """            from dense_layer2_shared_reference import before_gate,after_gate
            gate = F.sigmoid(self.expert_gate(x)[0])
            before_gate(self.down_proj,out)
            out = gate * out
            after_gate(self.down_proj,out)""")
    out.mkdir(mode=0o700,exist_ok=False)
    for name,text in (("ie026_qwen4_prefill_boundary.py",first),("qwen3_moe.py",second)):
        (out/name).write_text(text)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("observer","consumer","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args(); stage(args.observer,args.consumer,args.out)

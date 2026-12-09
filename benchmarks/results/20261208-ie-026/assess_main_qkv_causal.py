"""Assess the scoped layer-three main QKV blend against frozen controls."""
import json
from pathlib import Path
import sys

from assess import wire
from assess_qsa3_causal import capture
from check_chain import compare_spans
from assess_layer3_attention import read_attention


def inspect(root):
    manifest=json.loads((root/"main-qkv-certificate.json").read_text())
    profiles={mode:root/"receipts"/mode for mode in ("disabled","noop","canonical")}
    control=profiles["disabled"]
    baseline=wire(control)
    output={}
    for mode,path in profiles.items():
        current=wire(path)
        for key in current:
            fields=("prompt_sha256","cached","committed","finish")
            if any(current[key][f]!=baseline[key][f] for f in fields):
                raise ValueError(f"changed input or response geometry in {mode}/{key}")
            if mode!="canonical" and current[key]!=baseline[key]:
                raise ValueError("no-op perturbed a frozen response")
        ranks={}
        for rank in (0,1):
            receipts=capture(path,"main-qkv-causal",rank)
            certificate=manifest[str(rank)]
            if any(row["mode"]!=mode or row["offsets"]!=certificate["offsets"] for row in receipts):
                raise ValueError("live main QKV scope does not match certified rows")
            disabled=capture(control,"main-qkv-causal",rank)
            if mode=="canonical":
                if any(row["output_sha256"]!=certificate["reference_sha256"] for row in receipts):
                    raise ValueError("live main QKV output does not match the canonical seal")
            elif [row["output_sha256"] for row in receipts]!=[row["output_sha256"] for row in disabled]:
                raise ValueError("stock projection changed in disabled/no-op control")
            for stage in ("layer3-operands","qsa3-causal","qkvz-causal","ple-causal"):
                if capture(path,stage,rank)!=capture(control,stage,rank):
                    raise ValueError(f"{mode} changed frozen earlier or indexer stage {stage}")
            left,right=(row["spans"] for row in capture(path,"producer-spans",rank))
            spans=compare_spans(left,right)
            if spans["3:attention-input"]:
                raise ValueError("main QKV input differs by placement")
            old=capture(control,"producer-spans",rank)
            for a,b in zip(old,(left,right),strict=True):
                if a["spans"]["3:attention-input"]!=b["3:attention-input"]:
                    raise ValueError("upstream input changed between arms")
            a,b=read_attention(path,rank)
            if a["offsets"]!=b["offsets"]:
                raise ValueError("attention offsets changed")
            attention={stage:[i for i,x,y in zip(a["offsets"],a["stages"][stage]["rows"],b["stages"][stage]["rows"],strict=True) if x!=y]
                       for stage in a["stages"]}
            if mode=="canonical" and set(attention["qkv"])&set(certificate["offsets"]):
                raise ValueError("live certified rows still differ at the observed main QKV boundary")
            ranks[rank]={"sample_difference_offsets":attention,
                         "full_span_different_counts":{name:len(diff) for name,diff in spans.items()}}
        output[mode]={"matches_disabled_wire":{"/".join(key):baseline[key]==current[key] for key in baseline},
                      "ranks":ranks}
    return output


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2))

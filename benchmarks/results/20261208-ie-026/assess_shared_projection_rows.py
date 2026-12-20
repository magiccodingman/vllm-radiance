"""Compare shared operation-family hooks with their validated individual controls."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from assess import wire
from assess_qsa3_causal import capture
from assess_layer3_attention import read_attention


def assess(previous, current):
    old,new=wire(previous),wire(current)
    if old!=new:
        raise ValueError("shared projection helper changed published wire fields")
    sites=("producer-spans","early-producers","layer3-operands","layer7-operands","qkvz-layer4",
           "qsa3-causal","qkvz-causal","ple-causal","main-qkv-causal","gdn4-causal","gdn-family")
    result={}
    for rank in (0,1):
        if read_attention(previous,rank)!=read_attention(current,rank):
            raise ValueError(f"shared projection helper changed the QSA attention witness on rank {rank}")
        result[rank]={}
        for key in sites:
            a,b=(capture(root,key,rank) for root in (previous,current))
            if a!=b:
                raise ValueError(f"shared projection helper changed {key} on rank {rank}")
            result[rank][key]=sha256(json.dumps(b,sort_keys=True).encode()).hexdigest()
    return {"exact_frozen_wire_responses":len(new),"ranks":result}


if __name__=="__main__":
    print(json.dumps(assess(*map(Path,sys.argv[1:])),indent=2))

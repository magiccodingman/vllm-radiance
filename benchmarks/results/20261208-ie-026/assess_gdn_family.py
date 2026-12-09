"""Check GDN operation-family evidence under the frozen main-QKV intervention."""
import json
from pathlib import Path
import sys

from assess import wire
from assess_qsa3_causal import capture


STAGES=("hip-input","generic-input","qkvz","ba","post-conv","core","gate-z","normalized")


def assess(previous, current):
    if wire(previous) != wire(current):
        raise ValueError("GDN observer changed canonical wire")
    output={}
    for rank in (0,1):
        for site in ("producer-spans","early-producers","layer3-operands","layer7-operands",
                     "qsa3-causal","qkvz-causal","ple-causal","main-qkv-causal"):
            if capture(previous,site,rank) != capture(current,site,rank):
                raise ValueError(f"GDN observer changed {site} at rank {rank}")
        a,b=(row["stages"] for row in capture(current,"gdn-family",rank))
        if a.keys()!=b.keys():
            raise ValueError("GDN observed different paths between placements")
        stats={}
        for layer in (4,5,6):
            layer_stats={}
            for stage in STAGES:
                site=f"{layer}:{stage}"
                if site not in a:
                    continue
                fields=("shape","dtype","offsets")
                if any(a[site][f]!=b[site][f] for f in fields):
                    raise ValueError(f"stage descriptor differs at {site}")
                offsets=a[site]["offsets"]
                rows=[offset for offset,left,right in zip(offsets,a[site]["rows"],b[site]["rows"],strict=True) if left!=right]
                layer_stats[stage]=dict(rows=len(offsets),different=len(rows),first_offsets=rows[:16])
            if "qkvz" not in layer_stats or not {"generic-input","hip-input"}.intersection(layer_stats):
                raise ValueError(f"GDN projection or input not observed at layer {layer}")
            stats[layer]=layer_stats
        output[rank]=stats
    return {"fidelity":True,"ranks":output}


if __name__=="__main__":
    previous,current=map(Path,sys.argv[1:])
    print(json.dumps(assess(previous,current),indent=2))

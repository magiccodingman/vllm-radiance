"""Separate packed projection, restored state and recurrence entry differences."""
import json
from pathlib import Path
import sys

from assess import wire
from assess_qsa3_causal import capture


def matching_stage(before, after, rank, name):
    if capture(before,name,rank)!=capture(after,name,rank):
        raise ValueError(f"frozen {name} changed at rank {rank}")


def summarize(previous, current):
    if wire(previous)!=wire(current):
        raise ValueError("layer-5 observer changed frozen canonical wire")
    result={}
    for rank in (0,1):
        for name in ("early-producers","layer3-operands","main-qkv-causal","gdn4-causal",
                     "qsa3-causal","qkvz-causal","ple-causal","layer7-operands"):
            matching_stage(previous,current,rank,name)
        for a,b in zip(capture(previous,"producer-spans",rank),
                       capture(current,"producer-spans",rank),strict=True):
            if set(b["spans"]) > set(a["spans"]) or any(a["spans"].get(k)!=v for k,v in b["spans"].items()):
                raise ValueError("frozen full producer span changed")
        a,b=capture(current,"gdn5-recurrence",rank)
        if a["path"]!=b["path"] or a["has_initial_state"]!=b["has_initial_state"]:
            raise ValueError("layer-5 placements use different recurrence ownership semantics")
        for row in (a,b):
            index=row["focal_index"]
            starts=row["query_offsets"]
            if starts[index+1]-starts[index]!=1424:
                raise ValueError("invalid layer-5 focal recurrence span")
        planes={}
        for name,rows in a["row_hashes"].items():
            peer=b["row_hashes"][name]
            if len(rows)!=1424 or len(peer)!=1424:
                raise ValueError(f"incomplete recurrent plane {name}")
            diffs=[i for i,(x,y) in enumerate(zip(rows,peer,strict=True)) if x!=y]
            planes[name]={"rows_different":len(diffs),"first_offsets":diffs[:20]}
        gdn_a,gdn_b=capture(current,"gdn-family",rank)
        left=gdn_a["stages"]["5:qkvz"]
        right=gdn_b["stages"]["5:qkvz"]
        if left["shape"]!=right["shape"] or len(left["rows"])!=1424 or len(right["rows"])!=1424:
            raise ValueError("invalid layer-5 packed projection span")
        rows=[i for i,(x,y) in enumerate(zip(left["rows"],right["rows"],strict=True)) if x!=y]
        result[rank]={"path":a["path"],"uses_initial_state":a["has_initial_state"],
                      "initial_state_exact":a["initial_state_sha256"]==b["initial_state_sha256"],
                      "qkvz_rows_different":len(rows),"qkvz_first_offsets":rows[:20],
                      "planes":planes}
    return {"exact_frozen_wires":4,"ranks":result}


if __name__=="__main__":
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),indent=2))

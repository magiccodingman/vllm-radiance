from pathlib import Path
import json,sys
from run_betterbench_receipted import summarize

def records(root,n):
    d=Path(root)/"direct/receipts"
    assert summarize(d)["requests"]=={"ok":n}
    return [json.loads(f.read_text())["record"] for f in sorted(d.glob("request-*.json"))]
old=records(sys.argv[1],24)
new=records(".",8)
def same(a,b):
    return all(a[k]==b[k] for k in ("messages_sha256","text_sha256","prompt_tokens","finish_reason","completion_tokens"))
def trace(mode,rank):
    t=json.loads(Path(f"trace/{mode}-156-{rank}.json").read_text())
    assert sorted(map(int,t))==[27]
    assert all(x["stamp"]==[35] for x in t.values())
    return t
out=dict(session=Path.cwd().name,history=[same(new[j],old[k]) for j,k in enumerate((0,3,6,7,12,13,18,19))],checks=[])
for mode in ("pair1","pair2","pair3"):
    meta=json.loads(Path(f"trace/{mode}-156.jsonl").read_text())
    assert meta["loc"]==[0,57,151] and meta["positions"]==[56,93]
    for rank in (0,1):
        a,b=trace("solo",rank),trace(mode,rank)
        a,b=a["27"],b["27"]
        assert a["ops"][:3]==b["ops"][:3]
        assert a["ops"][3]!=b["ops"][3]
        vals={}
        for j,name in enumerate(("router","shared_gate","gate_up","down","shared","experts")):
            left,right=a["sizes"][j],b["sizes"][j]
            if left[0]==94 and right[0]==151 and left[1]==right[1] and left[1]>0:
                vals[name]=dict(width=left[1],match=a["extras"][j]==b["extras"][j])
            else:
                vals[name]=dict(unverified=[left,right])
        out["checks"].append(dict(mode=mode,rank=rank,values=vals))
assert all(out["history"])
print(json.dumps(out,indent=2))

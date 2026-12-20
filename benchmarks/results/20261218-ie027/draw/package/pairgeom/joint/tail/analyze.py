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
    assert sorted(map(int,t))==[0,1,2,3,7,15,31,39]
    assert all(x["stamp"]==list(range(94)) for x in t.values())
    return t
out=dict(session=Path.cwd().name,history=[same(new[j],old[k]) for j,k in enumerate((0,3,6,7,12,13,18,19))],checks=[])
for mode in ("pair1","pair2","pair3"):
    meta=json.loads(Path(f"trace/{mode}-156.jsonl").read_text())
    assert meta["loc"]==[0,57,151] and meta["positions"]==[56,93]
    for rank in (0,1):
        a,b=trace("solo",rank),trace(mode,rank)
        diffs=[]
        for layer in sorted(a,key=int):
            for i,name in enumerate(("attention_input","attention_output","mlp_input","mlp_output")):
                x,y=a[layer]["ops"][i],b[layer]["ops"][i]
                assert len(x)==len(y)==94
                delta=[j for j in range(94) if x[j]!=y[j]]
                if delta:
                    diffs.append(dict(site=f"{layer}.{name}",count=len(delta),first=delta[:5]))
        out["checks"].append(dict(mode=mode,rank=rank,diffs=diffs[:4]))
print(json.dumps(out,indent=2))

from pathlib import Path
from hashlib import sha256
import sys,json
from run_betterbench_receipted import summarize

def records(root,n):
    p=Path(root)/"direct/receipts"
    assert summarize(p)["requests"]=={"ok":n}
    return [json.loads(f.read_text())["record"] for f in sorted(p.glob("request-*.json"))]

def same(a,b):
    return all(a[k]==b[k] for k in ("messages_sha256","text_sha256","prompt_tokens","finish_reason","completion_tokens"))

old=records(sys.argv[1],24)
previous=records(sys.argv[2],12)[10]
new=records(".",10)
out=dict(session=Path.cwd().name,manifest=sha256(Path("direct/inputs.sha256").read_bytes()).hexdigest(),
         solo=[same(new[i],old[2]) for i in (0,1)],checks={})
assert all(out["solo"])
def read(name,rank):
    lines=Path(f"trace/180-{name}-{rank}.jsonl").read_text().splitlines()
    events=[json.loads(line) for line in lines]
    owner=next(e["owner"] for e in events if e["loc"]==[0,95] and e["pos"]==94)
    seq=[e for e in events if e["owner"]==owner]
    assert [e["pos"] for e in seq]==list(range(94,159))
    for e in seq:
        assert sorted(map(int,e["sites"]))==[1]
        assert all(vals[0]==(0 if e["loc"]==[0,95] else e["pos"]) for vals in e["sites"].values())
    return seq

for i,mode in enumerate(("late-off","late-36","late-36-repeat","late-36-control")):
    target,peer=new[2+2*i:4+2*i]
    assert target["messages_sha256"]==old[2]["messages_sha256"]
    cell=out["checks"][mode]=dict(r53=same(target,previous),solo=same(target,old[2]),r52_late=same(target,old[16]),
        peer=same(peer,old[17]),length=target["completion_tokens"],ranks=[])
    if mode in ("late-off","late-36-control"):
        continue
    for rank in (0,1):
        ref=read("solo",rank)
        test=read(mode,rank)
        mix=next(e for e in test if e["loc"]==[0,1,58])
        assert sha256(bytes(8192*4)).hexdigest() not in mix["sites"]["1"]
        changes=[]
        for a,b in zip(ref,test):
            diffs=[f"{layer}.{op}" for layer in sorted(a["sites"],key=int)
                   for j,op in enumerate(("input","qkvz","ba","core","z","norm","output"),1)
                   if a["sites"][layer][j]!=b["sites"][layer][j]]
            if diffs or a["hidden"]!=b["hidden"]:
                changes.append(dict(position=b["pos"],loc=b["loc"],first=diffs,hidden=a["hidden"]!=b["hidden"]))
        cell["ranks"].append(dict(rank=rank,join=mix["pos"],changed=len(changes),first=changes[:3]))
print(json.dumps(out,indent=2))

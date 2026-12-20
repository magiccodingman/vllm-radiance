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

old=records(sys.argv[1],16)[8:]
new=records(".",8)
out=dict(session=Path.cwd().name,manifest=sha256(Path("direct/inputs.sha256").read_bytes()).hexdigest(),
         fidelity=[same(new[i],old[k]) for i,k in enumerate((0,0,2,3,2,3,2,3))], checks=[])
def read(name,rank):
    lines=Path(f"trace/204-{name}-{rank}.jsonl").read_text().splitlines()
    events=[json.loads(line) for line in lines]
    return events
for rank in (0,1):
    ref=read("solo",rank)
    for mode in ("late","late-repeat"):
        events=read(mode,rank)
        mix=next(e for e in events if e["loc"]==[0,1,56])
        def at(seq,pos):
            e,=[q for q in seq if q["pos"]==pos]
            assert sorted(map(int,e["sites"]))==[3]
            assert all(vals[0]==pos for vals in e["sites"].values())
            return e
        for pos in (mix["pos"]-1,mix["pos"]):
            a,b=at(ref,pos),at(events,pos)
            assert a["loc"]==[0,1]
            diffs=[f"{layer}.{op}" for layer in sorted(a["sites"],key=int)
                   for j,op in enumerate(("input","qkv","query","selection","attention","gated","output"),1)
                   if a["sites"][layer][j]!=b["sites"][layer][j]]
            out["checks"].append(dict(rank=rank,mode=mode,position=pos,loc=b["loc"],
                differences=diffs,hidden_changed=a["hidden"]!=b["hidden"]))
print(json.dumps(out,indent=2))

"""Associate paired API responses with actual prefill boundaries by distinct prompt lengths."""
import json,sys
from pathlib import Path
from run_betterbench_receipted import summarize

root=Path("direct/receipts")
assert summarize(root)["requests"]=={"ok":24}
rows=[json.loads(f.read_text())["record"] for f in sorted(root.glob("request-*.json"))]
old=json.loads(Path(sys.argv[1]).read_text())["arms"]
out=dict(session=Path.cwd().name,cases={})
def same(a,b):
    assert a["messages_sha256"]==b["messages_sha256"]
    return all(a[k]==b[k] for k in ("text_sha256","completion_tokens","finish_reason"))

refs={}
for mode in ("solo","peer","pair1","pair2","pair3"):
    for i in ("156","172","180"):
        trace=[json.loads(line) for line in Path(f"trace/{mode}-{i}.jsonl").read_text().splitlines()]
        first={}
        for e in trace:
            for j,n in enumerate(e["lens"]):
                if e["pre"][j]:
                    assert e["positions"][j]==n-1 and n not in first
                    first[n]=e["hidden"][j]
        if mode in ("solo","peer"):
            t=rows.pop(0)
            assert len(first)==1
            refs[i,mode]=t,first[t["prompt_tokens"]]
            if mode=="solo":
                assert same(t,old["direct"]["cases"][i]["solo"]["target"])
            continue
        pair=rows[:2]
        del rows[:2]
        assert len(first)==2
        entry=dict(geometry=[e["loc"] for e in trace],positions=[e["positions"] for e in trace])
        for k,t in zip(("solo","peer"),pair):
            ref,h=refs[i,k]
            key="target" if k=="solo" else k
            entry[key]=dict(hidden_match=first[t["prompt_tokens"]]==h,solo_match=same(t,ref),
                length=t["completion_tokens"],prompt=t["prompt_tokens"],
                previous=[lane for lane in old if same(t,old[lane]["cases"][i]["paired"][key])])
        out["cases"].setdefault(i,[]).append(entry)
assert not rows
print(json.dumps(out,indent=2))

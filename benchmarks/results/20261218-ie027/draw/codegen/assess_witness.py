"""Compare matched ordinary runs with both standard witnesses and solo IDs."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from run_betterbench_receipted import summarize

PLAN = [[147],[154],[145,147],[153,154],list(range(144,150)),
        list(range(152,156)),[147,145],[154,153],[147],[154]]
ORIGINAL = [Path("../ie027-aligned8-dgdnbxfi/direct"), Path("../ie027-standard8-wcSJd1Fu/draft")]
FIELDS = ("text_sha256","finish_reason","completion_tokens")


def read(d,i):
    return json.loads((d/"receipts"/f"request-{i:06d}.json").read_text())["record"]


def equal(a,b):
    assert all(a[k]==b[k] for k in ("messages_sha256","prompt_tokens","prompt_id"))
    return all(a[k]==b[k] for k in FIELDS)


def interval(r):
    return r["offset_ns"]/1e6+r["ttft_ms"], (r["offset_ns"]+r["elapsed_ns"])/1e6


def check(d, solo, baseline, plan):
    journal=summarize(d/"receipts")
    assert journal["status"]=="complete" and journal["requests"]=={"ok":sum(map(len,plan))}
    ids=[json.loads(x) for x in (d/"focus.jsonl").read_text().splitlines()]
    assert len(ids)==sum(i in solo for wave in plan for i in wave)
    result={"manifest":sha256((d/"inputs.sha256").read_bytes()).hexdigest(),
            "different_from_baseline":[],"focus":[]}
    n=0
    for wave in plan:
        rows=[read(d,n+i+1) for i in range(len(wave))]
        for i,(idx,r) in enumerate(zip(wave,rows)):
            n+=1
            if not equal(r,read(baseline,n)):
                result["different_from_baseline"].append([n,idx])
            refs=[equal(r,read(path,idx)) for path in ORIGINAL]
            if len(wave)==24 and n<=24 and not refs[0]:
                result.setdefault("wave_different_from_target",[]).append(idx)
            if idx not in solo:
                continue
            seq=ids.pop(0)
            assert len(seq)==r["completion_tokens"]==len(solo[idx])
            first=next((j for j,(x,y) in enumerate(zip(seq,solo[idx])) if x!=y),None)
            a,b=interval(r)
            peers={}
            for other,peer in zip(wave,rows):
                c,e=interval(peer)
                if other!=idx and min(b,e)>max(a,c):
                    peers[other]=round(min(b,e)-max(a,c),1)
            timing = round((rows[1]["offset_ns"]-r["offset_ns"])/1e6,2) if len(rows)==2 and i==0 else None
            result["focus"].append(dict(peer_arrival_ms=timing,n=n,idx=idx,original_direct=refs[0],original_draft=refs[1],
                first_id_delta=first,peer_overlap_ms=peers,ids_sha256=sha256(json.dumps(seq).encode()).hexdigest()))
    return result


if __name__=="__main__":
    wave = sys.argv[1:] == ["--wave"]
    mixed = wave or sys.argv[1:] == ["--mixed"]
    plan = PLAN[:2]+[[145,147],[153,154]]*2+[[147,148],[154,155]]+PLAN[2:] if mixed else PLAN
    if wave:
        plan=[list(range(136,160))]+[[153,154,155]]*4
    offsets = sys.argv[1:] == ["--offsets"]
    if offsets:
        plan=[[142]]+[[142,143]]*5+[[142],[154]]+[[154,155]]*4+[[154]]
    scalar = sys.argv[1:] == ["--scalar"]
    if scalar:
        plan=[]
        for i in (142,154):
            plan += [[i],[i-1,i],[i+1,i],[i-1,i],[i,i+1],[i]]
    lanes = ("control","candidate") if mixed or scalar else ("direct","draft")
    direct=Path("../ie027-witness-GRQLWcaT/direct") if mixed else Path("direct")
    if scalar:
        direct=Path("../ie027-offset-fPwzQ9oO/direct")
    if offsets or scalar:
        ids=list(map(json.loads,(direct/"focus.jsonl").read_text().splitlines()))
        solo={142:ids[0],154:ids[7]}
    else:
        solo=dict(zip((147,154),map(json.loads,(direct/"focus.jsonl").read_text().splitlines()[:2])))
    print(json.dumps({lane:check(Path(lane),solo,Path(lanes[0]),plan) for lane in lanes},indent=2))

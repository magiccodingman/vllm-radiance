"""Run from the guarded pair directory with both lanes complete."""
import json
from pathlib import Path
from hashlib import sha256
from run_betterbench_receipted import summarize

def read(path, n):
    return json.loads((path / f"request-{n:06}.json").read_text())["record"]

def delta(a, b):
    assert all(a[k] == b[k] for k in ("messages_sha256","prompt_tokens","prompt_id"))
    return [k for k in ("text_sha256","completion_tokens","finish_reason") if a[k]!=b[k]]

def overlap(a,b):
    end=min(x["offset_ns"]+x["elapsed_ns"] for x in (a,b))/1e6
    start=max(x["offset_ns"]/1e6+x["ttft_ms"] for x in (a,b))
    return round(end-start,2)

def metric(path, key):
    return sum(float(x.split()[-1]) for x in path.read_text().splitlines()
               if x.startswith("vllm:spec_decode_num_"+key+"_total{"))

plan=[[163],[166],[162,163],[163,162],[164,163],[163,164],[165,166],[164,166],
      list(range(160,172)),list(range(184,192)),list(range(160,172)),[163],[166]]
previous=[[i,i+1] if paired else [i] for paired in (False,True,True,False)
          for i in (156,172,180,204)]
result=dict(session=Path.cwd().name,lanes={})
for lane in ("direct","draft"):
    d=Path(lane)
    stats=result["lanes"][lane]={"manifest":sha256((d/"inputs.sha256").read_bytes()).hexdigest()}
    for folder,groups in (("receipts",plan),("prior",previous)):
        path=d/folder
        j=summarize(path)
        count=sum(map(len,groups))
        assert j["status"]=="complete" and j["requests"]=={"ok":count}, j["requests"]
        info=stats[folder]=dict(count=count,vs_direct=[],vs_first=[],vs_previous_direct=[],overlaps_ms=[])
        if folder!='prior': del info['vs_previous_direct']
        info['content_present']=info['stopped']=0
        first={}
        n=0
        for group in groups:
            rows=[]
            for idx in group:
                n+=1
                row=read(path,n)
                rows.append(row)
                info['content_present']+=int('content' in row['text_sha256'])
                info['stopped']+=int(row['finish_reason']=='stop')
                if idx in (163,166) and idx not in first:
                    info[str(idx)]=dict(text=row['text_sha256'],finish=row['finish_reason'],tokens=row['completion_tokens'])
                comparisons={"vs_direct":read(Path("direct")/folder,n),"vs_first":first.setdefault(idx,row)}
                if folder=="prior":
                    comparisons["vs_previous_direct"]=read(Path("../ie027-jointreplay-ra3cwbPW/direct/receipts"),n)
                for key,ref in comparisons.items():
                    diff=delta(row,ref)
                    if diff:
                        info[key].append([n,idx,diff])
            if len(group)==2:
                info["overlaps_ms"].append(overlap(*rows))
    stats['smoke_decode_s']=sum(float(x.split()[-1]) for x in (d/'before').read_text().splitlines()
                                if x.startswith("vllm:request_decode_time_seconds_sum{"))
    samples=[json.loads(x) for x in (d/"counters.jsonl").read_text().splitlines()]
    for k in ("num_requests_running","num_requests_waiting","num_preemptions_total"):
        stats[k]=max(x[k] for x in samples)
    for key in ("drafts","draft_tokens","accepted_tokens"):
        stats[key]=metric(d/"metrics",key)-metric(d/"before",key)
print(json.dumps(result,indent=2))

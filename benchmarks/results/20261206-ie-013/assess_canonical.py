"""Compare independent canonical workers and the retained references."""
from pathlib import Path
from datetime import datetime
import json

import subprocess
import sys
from qwen_r9700_lab.diagnostic_contract import authenticate,private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id,load_steps,request_telemetry
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations

root,original=map(Path,sys.argv[1:3])
forced_target=Path(sys.argv[3]) if len(sys.argv)==4 else None
fields=("ids","text","finish")
def get(path):
    return {(v["arm"],v["repeat"]):v for v in map(json.loads,path.read_text().splitlines())}
def equals(a,b):
    return all(a[k]==b[k] for k in fields)
def changes(left,right):
    results=[]
    for (a,b),rl in left.items():
        rr=right[a,b]
        for i,(x,y) in enumerate(zip(rl["outputs"],rr["outputs"],strict=True)):
            if not equals(x,y):
                j=next((j for j,(t,u) in enumerate(zip(x["ids"],y["ids"])) if t!=u),None)
                if j is None and len(x["ids"])!=len(y["ids"]):j=min(len(x["ids"]),len(y["ids"]))
                results.append({"wave":a,"repeat":b,"peer":i,"first_differing_output_index":j,
                                "text_equal":x["text"]==y["text"],"finish_equal":x["finish"]==y["finish"]})
    return results
def controls(rows):
    return all(v["peak_request_count"]==2 and not any(v[k] for k in ("sample_errors","load_bytes","preemptions","external_hits"))
               and all(o["cached"]==10880 for o in v["outputs"]) for v in rows.values())
def repeat(rows):
    return sum(equals(a,b) for turn in (0,1) for a,b in zip(rows["device-a",turn]["outputs"],rows["device-b",turn]["outputs"],strict=True))
def telemetry(rows,logs):
    accept=proposed=0
    geometry={}
    steps=load_steps(logs)
    for key,v in rows.items():
        sizes=[]
        for i,o in enumerate(v["outputs"]):
            peer=v["outputs"][1-i]["request_id"]
            trace=request_telemetry(o["request_id"],peer,*steps)
            prefill,=[r["rows"] for r in trace["schedule"]
                       if any(row["before"]==10880 and row["request"]==trace["request"] for row in r["rows"])]
            sizes.append(sum(row["scheduled"] for row in prefill))
            for row in trace["verifier_rows"]:
                accept+=row["accepted_draft_count"]
                proposed+=row["accepted_draft_count"]+row["rejected_draft_count"]
        geometry[f"{key[0]}:{key[1]}"]=sizes
    return {"prefill_batch_rows":geometry,"observed_draft_commits":accept,"observed_draft_proposals":proposed}
def elapsed(path):
    born = int(subprocess.check_output(["stat","-c","%W",str(path)],text=True).strip())
    return path.stat().st_mtime-born if born>0 else None

out={"target":{},"verifier":{},"forced":{}}
saved={}
for mode,lane,label,old_lane in (("target","target","T","target/T0"),
                                ("verifier","width-three","V","width-three/B0")):
    d=root/lane
    old=get(original/old_lane/"receipt.jsonl")
    for i in (0,1):
        p=d/f"{label}{i}"
        f=p/"receipt.jsonl"
        if not f.exists() or not (p/"server.log").exists():continue
        rows=get(f); assert len(rows)==4
        base={"strict_controls":controls(rows),"repeatability":repeat(rows),
              "comparison_reference":"stock target" if mode=="target" else "QKV-only verifier",
              "changed_vs_reference":changes(old,rows),
              "paired_output_tokens":sum(len(o["ids"]) for v in rows.values() for o in v["outputs"])}
        seconds=elapsed(f)
        if seconds:
            base.update(replay_wall_seconds_approx=seconds,replay_tokens_per_second_approx=base["paired_output_tokens"]/seconds)
        base.update(telemetry(rows,p/"server.log"))
        saved[mode,i]=rows
        if mode=="verifier":
            base["changed_vs_stock_target"]=changes(get(original/"target/T0/receipt.jsonl"),rows)
        if mode=="verifier" and ("target",i) in saved:
            c=changes(saved["target",i],rows)
            base.update(canonical_cross_mode_exact=8-len(c),changed_vs_canonical_target=c)
        out[mode][i]=base
    if forced_target is not None:
        d=forced_target/lane
    f=d/"forced-status.txt"
    if f.exists():
        status=int(f.read_text())
        out["forced"][mode]={"exit":status}
        if status:continue
        log=d/"evidence/raw-logits.jsonl"
        raw=list(map(json.loads,log.read_text().splitlines()))
        forced=list(json.loads((d/"forced.json").read_text()))
        keys = [v["key"] for v in forced]
        for v in forced:
            key=v["key"]
            plan=private_json(d/"history"/(key+".json"))
            authenticate(plan)
            history=ForcedHistory(tuple(plan["prefix"]),tuple(plan["suffix"]))
            matches=[x for x in raw if exact_native_id(x["request"],"ie004-"+key)]
            obs=native_logit_observations(matches,history,6)
            s=request_telemetry("ie004-"+key,"ie004-"+next(other for other in keys if other!=key),*load_steps(d/"forced.log"))
            prefill=[list(map(lambda item:item["scheduled"],p["rows"])) for p in s["schedule"]
                     if any(item["before"]==10880 and item["request"]==s["request"] for item in p["rows"])]
            v["positions"]=[o.position for o in obs]
            v["post_reduction_hashes"]=[o.value_sha256 for o in obs]
            head=[]
            for rank in (0,1):
                h=d/"evidence"/f"head-input-rank-{rank}.jsonl"
                expected=[x for x in map(json.loads,h.read_text().splitlines()) if exact_native_id(x["request"],"ie004-"+key)]
                head.append([o.value_sha256 for o in native_logit_observations(expected,history,6)])
            v["head_input_hashes_by_rank"]=head
            v["native_prefill_geometry"]=prefill
            v.pop("key");v.pop("tokens")
        out["forced"][mode]["roles"]=forced
if all("roles" in out["forced"].get(x,{}) for x in ("target","verifier")):
    totals=[]
    inputs=[]
    for a,b in zip(out["forced"]["target"]["roles"],out["forced"]["verifier"]["roles"],strict=True):
        assert a["history_sha256"]==b["history_sha256"] and a["positions"]==b["positions"]
        totals.append(sum(x==y for x,y in zip(a["post_reduction_hashes"],b["post_reduction_hashes"],strict=True)))
        inputs.append([sum(x==y for x,y in zip(z,q,strict=True))
                       for z,q in zip(a["head_input_hashes_by_rank"],b["head_input_hashes_by_rank"],strict=True)])
    out["forced"]["exact_by_role"]=totals
    out["forced"]["head_input_exact_by_role_and_rank"]=inputs
print(json.dumps(out,indent=2))

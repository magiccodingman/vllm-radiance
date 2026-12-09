"""Summarize the four-wave crossover without exposing prompt or output IDs."""
import argparse
import hashlib
import json
from pathlib import Path

from qwen_r9700_lab.diagnostic_contract import authenticate
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
parser.add_argument('previous', type=Path)
parser.add_argument('--split-controls', action='store_true')
args = parser.parse_args()
root, previous = args.root, args.previous
fields = ("ids", "text", "finish")
markers = {"qkv": "IE009 verified rank-local QKV dispatch", "qsa": "IE010 layer-3 QSA M1", "vocabulary": "IE010 vocabulary M1"}
fixture = json.loads((previous/"width-three/receipt.failure.json").read_text())
authenticate(fixture)

def exact(a, b):
    return all(a[k]==b[k] for k in fields)

def row_match(left, right):
    return [exact(a,b) for a,b in zip(left["outputs"],right["outputs"],strict=True)]

def control(row):
    return (row["peak_request_count"] == 2 and not row["sample_errors"] and
            not row["external_hits"] and not row["load_bytes"] and not row["preemptions"]
            and [t["cached"] for t in row["outputs"]] == [10880,10880])

def read(cell):
    rows = {}
    for line in (cell/"receipt.jsonl").read_text().splitlines():
        row=json.loads(line)
        rows[(row["arm"],row["repeat"])]=row
    assert len(rows)==4
    return rows

def assess(dir):
    rows=read(dir)
    log=dir/"server.log"
    steps=load_steps(log)
    raw=log.read_text()
    prefill={}
    full_schedule={}
    decision_records={}
    for key, row in rows.items():
        geometries=[]
        complete_schedules=[]
        candidate_decisions=[]
        ids=[r["request_id"] for r in row["outputs"]]
        for i, external in enumerate(ids):
            peer=ids[1-i]
            trace=request_telemetry(external,peer,*steps)
            def identity(r):
                return 0 if r==trace["request"] else 1 if exact_native_id(r,peer) else 2
            scheduled = [
                [[identity(r["request"]),r["before"],r["scheduled"],r["drafts"],r["prompt"]] for r in q["rows"]]
                for q in trace["schedule"]
            ]
            geometry,=[q for q in scheduled if any(r[0]==0 and r[1]==10880 for r in q)]
            geometries.append(geometry)
            complete_schedules.append(scheduled)
            decisions = [q for q in trace["verifier_rows"] if 12298 in q["positions"]]
            candidate_decisions.append(None if len(decisions) != 1 else (decisions[0]["positions"], decisions[0]["input_ids"]))
        prefill[key]=geometries
        full_schedule[key]=complete_schedules
        decision_records[key]=candidate_decisions
    path=dir/"receipt.failure.json"
    seal_match=None
    if path.exists():
        v=json.loads(path.read_text())
        authenticate(v)
        seal_match=v["fixture"]==fixture["fixture"]
    return rows,prefill,{
        "_full_schedule":full_schedule,
        "_decision_records":decision_records,
        "all_strict_resource_controls":all(control(row) for row in rows.values()),
        "runner_prompt_hashes_match_original": seal_match,
        "verifier_dispatch_log_counts":{name:raw.count(value) for name,value in markers.items()},
        "log_sha256":hashlib.sha256(log.read_bytes()).hexdigest(),
        "receipt_sha256":hashlib.sha256((dir/"receipt.jsonl").read_bytes()).hexdigest(),
    }

original,original_geometry,original_meta=assess(previous/"target")
_,original_verifier_geometry,_=assess(previous/"width-three")
targets=[assess(root/"target"/f"T{n}") for n in range(2)]
def safe(meta):
    return {k:v for k,v in meta.items() if not k.startswith("_")}

result={"targets":[],"cells":{},"within_verifier_contrasts":[],"repeat_rounds":[],"fixture":fixture["fixture"]}
for rows,geom,meta in targets:
    result["targets"].append({**safe(meta),"original_target_prefill_geometry_exact_waves":sum(geom[k]==original_geometry[k] for k in rows),
                              "original_wire_exact":sum(sum(row_match(original[k],v)) for k,v in rows.items()),
                              "within_mode_exact":sum(sum(row_match(rows[("device-a",i)],rows[("device-b",i)])) for i in range(2))})
cells={}
labels = ("B0","E0","F0","F1","E1","B1") if args.split_controls else ("A0","B0","D0","C0","C1","D1","B1","A1")
for label in labels:
    d=root/"width-three"/label
    if not (d/"server.log").exists():
        continue
    rows,geo,res=cells[label]=assess(d)
    target=targets[int(label[1])]
    result["cells"][label]={**safe(res),
        "strict_original_target_exact":sum(sum(row_match(original[k],v)) for k,v in rows.items()),
        "within_mode_exact":sum(sum(row_match(rows[("device-a",i)],rows[("device-b",i)])) for i in range(2)),
        "original_verifier_prefill_geometry_exact_waves":sum(geo[k]==original_verifier_geometry[k] for k in rows),
        "verifier_vs_target_prefill_geometry_exact_waves":sum(geo[k]==target[1][k] for k in rows),
        "owner_prefill_batch_rows":{f"{k[0]}:{k[1]}":[sum(t[2] for t in q) for q in g] for k,g in geo.items()},
    }
def contrast(keys):
    pairs=[]
    for label in keys:
        if label not in cells:
            return
        pairs.append(cells[label])
    (lr,lg,lm),(rr,rg,rm)=pairs
    matched=[k for k in lr if lg[k]==rg[k] and control(lr[k]) and control(rr[k])
             and lr[k]["arrival_first_index"]==rr[k]["arrival_first_index"]]
    # Output equality is measured independently from geometry. Geometry is
    # qualification for a causal comparison, never a denominator replacement.
    target_matched=[k for k in matched if
                    lg[k]==targets[int(keys[0][1])][1][k] and rg[k]==targets[int(keys[1][1])][1][k]]
    return {"pair":keys,"valid_prefill_geometry_matched_waves":len(matched),
            "decision_12298_same_native_positions_and_input_rows":sum(a is not None and a==b for k in matched for a,b in zip(lm["_decision_records"][k],rm["_decision_records"][k])),
            "complete_native_schedule_matched_waves":sum(lm["_full_schedule"][k]==rm["_full_schedule"][k] for k in matched),
            "matched_waves_with_both_target_prefill_geometries":len(target_matched),
            "wire_unchanged_matches_from_matched_waves":sum(sum(row_match(lr[k],rr[k])) for k in matched),
            "left_original_exact_from_matched_waves":sum(sum(row_match(lr[k],original[k])) for k in matched),
            "right_original_exact_from_matched_waves":sum(sum(row_match(rr[k],original[k])) for k in matched)}
for block in ("0","1"):
    for x,y in (("BE","BF","EF") if args.split_controls else ("AB","AC","BD","CD")):
        row=contrast((x+block,y+block))
        if row is not None:
            result["within_verifier_contrasts"].append(row)
for arm in ("BEF" if args.split_controls else "ABCD"):
    row=contrast((arm+"0",arm+"1"))
    if row is not None:
        result["repeat_rounds"].append(row)
print(json.dumps(result,indent=2))

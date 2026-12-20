"""Validate the natural decode witness before comparing operation fingerprints."""
import json
from pathlib import Path
import sys
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry

root, original = map(Path, sys.argv[1:])
position = 12298
wire_fields = ("ids", "text", "finish", "cached")

def signature(v):
    return [[o[k] for k in wire_fields] for o in v["outputs"]]

def score(v, logs):
    rows = []
    ids = [r["request_id"] for r in v["outputs"]]
    for i in (0, 1):
        own, peer = ids[i], ids[1-i]
        t = request_telemetry(own, peer, *logs)
        def ident(value):
            return "owner" if exact_native_id(value,own) else "peer" if exact_native_id(value,peer) else "other"
        schedule = [[dict(r,request=ident(r["request"])) for r in k["rows"]] for k in t["schedule"]]
        trace = [{k:value for k,value in r.items() if k!="request"} for r in t["verifier_rows"]]
        rows.append((schedule, trace))
    return rows

def raw_decision(scores):
    current, = [r for r in scores[1][1] if position in r["positions"]]
    index = current["positions"].index(position)
    return {"positions":current["positions"],"input":current["input_ids"][index],
            "top_margin":current["raw_top_scores"][index][0]-current["raw_top_scores"][index][1],
            "num_requests":current["requests"],"total_drafts":current["batch_draft_count"]}

result={"arms":{},"ranks":[]}
all_on = {}
for lane, baseline in (("target",original/"target/T0"),("width-three",original/"width-three/B0")):
    d=root/lane
    if not (d/"server.log").is_file():
        continue
    logs=load_steps(d/"server.log")
    ref, = [v for v in map(json.loads,(baseline/"receipt.jsonl").read_text().splitlines()) if (v["arm"],v["repeat"])==("device-b",1)]
    reftrace=score(ref,load_steps(baseline/"server.log"))
    off,on = [json.loads((d/f"{m}.json").read_text()) for m in ("off","on")]
    a,b = [score(v,logs) for v in (off,on)]
    out={"wire_off_matches_original":signature(off)==signature(ref),
         "wire_on_matches_original":signature(on)==signature(ref),
         "arrival_order_bound":off["arrival_first_index"]==on["arrival_first_index"]==ref["arrival_first_index"],
         "schedule_off_matches_original":[k[0]==v[0] for k,v in zip(a,reftrace)],
         "schedule_on_matches_off":[k[0]==v[0] for k,v in zip(a,b)],
         "native_trace_off_matches_original":[k[1]==v[1] for k,v in zip(a,reftrace)],
         "native_trace_on_matches_off":[k[1]==v[1] for k,v in zip(a,b)],
         "original_native_decision":raw_decision(reftrace),
         "off_native_decision":raw_decision(a),
         "on_native_decision":raw_decision(b),
         "pinned_dispatch_markers":(d/"server.log").read_text().count("IE009 verified rank-local QKV dispatch")}
    ranks=[]
    for rank in (0,1):
        raw=[json.loads(l) for l in (d/f"captures/deferred-rank-{rank}.jsonl").read_text().splitlines()]
        assert all(exact_native_id(v["request"],on["outputs"][1]["request_id"]) for v in raw)
        assert next(v["observed_position"] for v in raw if v["stage"]=="logical-position")==position
        ranks.append({v["stage"]:v for v in raw})
    all_on[lane]=ranks
    out["probe_fidelity"]=all(
        all(v) if isinstance(v,list) else v
        for k,v in out.items() if k.endswith(("_original","_off")) or k=="arrival_order_bound")
    result["arms"][lane]=out
if len(all_on)==2:
    for rank, (x,y) in enumerate(zip(*all_on.values())):
        comparisons=[{"stage":k,"same_shape":l["shape"]==y[k]["shape"],"equal":l["sha256"]==y[k]["sha256"],
                      "native_rows":[l.get("rows"),y[k].get("rows")]} for k,l in x.items() if k in y]
        result["ranks"].append({"rank":rank,"stages":comparisons})
print(json.dumps(result,indent=2))

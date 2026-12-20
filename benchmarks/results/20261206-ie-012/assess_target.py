"""Assess independent target-worker recomputation and bounded state evidence."""
import json
from pathlib import Path
import re
import sys
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry

root, old = map(Path, sys.argv[1:])
position = 12298
fields = ("ids","text","finish","cached")
expected_geometry = [(0,12298,1),(1,10880,1417)]

def wire(x):
    return [tuple(v[k] for k in fields) for v in x["outputs"]]

def observe(wave, source):
    logs = load_steps(source)
    ids = [o["request_id"] for o in wave["outputs"]]
    arms=[]
    for role, req in enumerate(ids):
        peer = ids[1-role]
        t=request_telemetry(req,peer,*logs)
        def identity(name):
            if exact_native_id(name,req): return 0
            if exact_native_id(name,peer): return 1
            return -1
        schedule = [[dict(row, request=identity(row["request"])) for row in s["rows"]] for s in t["schedule"]]
        verifier=[{k:v for k,v in row.items() if k!="request"} for row in t["verifier_rows"]]
        arms.append((schedule,verifier))
    return arms

def raw_logits(path,external):
    hits=[]
    for line in path.read_text().splitlines():
        match=re.search(r"IE012 raw logits (\S+) (\(\d+,\)) (torch\.\w+) ([a-f0-9]{64})",line)
        if match and exact_native_id(match[1],external):
            hits.append({"shape":match[2],"dtype":match[3],"sha256":match[4]})
    result,=hits
    return result

def selected(path):
    rows={}
    for line in path.read_text().splitlines():
        row=json.loads(line)
        assert row["stage"] not in rows
        rows[row["stage"]]=row
    return rows

def archived(relative):
    p=old/relative
    wave,=[r for r in map(json.loads,(p/"receipt.jsonl").read_text().splitlines()) if (r["arm"],r["repeat"])==("device-b",1)]
    return wave,observe(wave,p/"server.log")

target,target_trace=archived("target/T0")
verifier,verifier_trace=archived("width-three/B0")

def summary(trace):
    record,=[r for r in trace[1][1] if position in r["positions"]]
    row=record["positions"].index(position)
    scores=record["raw_top_scores"][row]
    return {"positions":record["positions"],"input":record["input_ids"][row],
            "chosen":record["sampled_ids"][-1],"margin":scores[0]-scores[1]}

result={"archived_original_target":summary(target_trace),"archived_qkv_only":summary(verifier_trace),
        "executions":{},"state_equality":[]}
packets={}
for name in ("reference","scratch"):
    d=root/name
    log=d/"server.log"
    if not log.is_file():continue
    off,on=[json.loads((d/f"{m}.json").read_text()) for m in ("off","on")]
    a,b=[observe(v,log) for v in (off,on)]
    geometry,=[s for s in b[1][0] if any(v["request"]==0 and v["before"]==position for v in s)]
    measured=[(item["request"],item["before"],item["scheduled"]) for item in geometry]
    off_raw,on_raw=[raw_logits(log,v["outputs"][1]["request_id"]) for v in (off,on)]
    current={"original_wire_off":wire(off)==wire(target),"original_wire_on":wire(on)==wire(target),
             "peer_wire_exact":wire(on)[0]==wire(target)[0],"native_geometry":measured,
             "full_original_schedule_and_native_trace_off":a==target_trace,
             "full_off_on_schedule_and_trace":b==a,
             "full_logits_off_on_exact":off_raw==on_raw,
             "full_logits":on_raw,"decision":summary(b),
             "wall_seconds":[v.get("wave_wall_seconds") for v in (off,on)]}
    assert current["decision"]["input"]==20178
    result["executions"][name]=current
    caps=d/"captures"; packets[name]=[]
    for rank in (0,1):
        packet=selected(caps/f"deferred-rank-{rank}.jsonl")
        gdn={(phase,role):selected(caps/f"gdn-{phase}-{role}-rank-{rank}.jsonl")
             for phase in ("before","after") for role in (0,1)}
        req=on["outputs"][1]["request_id"]
        assert all(exact_native_id(v["request"],req) for v in packet.values())
        assert packet["logical-position"]["observed_position"]==position
        assert all(exact_native_id(v["request"],req) for packet2 in gdn.values() for v in packet2.values())
        ownership=[]
        for role in (0,1):
            before,after=(gdn[phase,role] for phase in ("before","after"))
            assert before["slot"]["metadata_values"]==after["slot"]["metadata_values"]
            assert before["bounds"]["metadata_values"]==after["bounds"]["metadata_values"]
            ownership.append({"slot":before["slot"]["metadata_values"][0],
                              "span":before["bounds"]["metadata_values"]})
        assert ownership[0]["slot"]!=ownership[1]["slot"] and min(x["slot"] for x in ownership)>=0
        assert [x["span"] for x in ownership]==[[0,1],[1,1418]]
        fingerprints={f"gdn0-{phase}-{role}-{type_}":values[type_]["sha256"]
                      for (phase,role),values in gdn.items() for type_ in ("convolution","recurrence")}
        fingerprints.update({k:packet[k]["sha256"] for k in ("kv-prev-before","kv-prev-after","kv-current-after")})
        packets[name].append((fingerprints,ownership))
    if (d/"without-peer.json").exists():
        neg=json.loads((d/"without-peer.json").read_text())
        t=request_telemetry(neg["request_id"],"no-peer",*load_steps(log))
        steps=[s["rows"] for s in t["schedule"] if any(v["request"]==t["request"] and v["before"]==position for v in s["rows"])]
        neg_raw=raw_logits(log,neg["request_id"])
        result["remove_peer_negative"]={"rows_per_selected_step":[sum(v["scheduled"] for v in s) for s in steps],
                                       "same_full_logits":neg_raw==on_raw,
                                       "same_output":tuple(neg[k] for k in fields)==wire(on)[1],
                                       "cached_tokens":neg["cached"],"wall_seconds":neg["wall_seconds"]}
if len(packets)==2:
    result["full_logits_reference_scratch_exact"]=(result["executions"]["reference"]["full_logits"]==result["executions"]["scratch"]["full_logits"])
    for rank,(reference,scratch) in enumerate(zip(packets["reference"],packets["scratch"])):
        x,ox=reference; y,oy=scratch
        result["state_equality"].append({"rank":rank,"selected_state_byte_equal":{k:x[k]==y[k] for k in x},
                                        "previous_kv_unchanged":[v["kv-prev-before"]==v["kv-prev-after"] for v in (x,y)],
                                        "gdn_owners":[ox,oy]})
print(json.dumps(result,indent=2))

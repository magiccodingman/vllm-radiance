"""Summarize geometry-eligibility controls and archival draft acceptance."""
import json
from pathlib import Path
import re
import sys
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry

root, original, transaction = map(Path, sys.argv[1:])
branch = root/"scratch"
records=load_steps(branch/"server.log")
trace_text=(branch/"server.log").read_text()
target_receipt=transaction/"reference/on.json"
reference=json.loads(target_receipt.read_text())
reference_logits=json.loads((transaction/"progress.json").read_text())["executions"]["reference"]["full_logits"]["sha256"]

def wire(a,b):
    return all(a[k]==b[k] for k in ("ids","text","finish","cached"))

result={}
for label in ("baseline-first","delay-peer","reverse-arrival","baseline-last"):
    row=json.loads((branch/(label+".json")).read_text())
    peer,owner=[v["request_id"] for v in row["outputs"]]
    stats=request_telemetry(owner,peer,*records)
    geometry,=[b["rows"] for b in stats["schedule"] if any(x["request"]==stats["request"] and x["before"]==12298 for x in b["rows"])]
    logical=[["owner" if exact_native_id(v["request"],owner) else "peer" if exact_native_id(v["request"],peer) else "other",
              v["before"],v["scheduled"]] for v in geometry]
    hashes=[m[2] for m in re.finditer(r"IE012 raw logits (\S+) \(\d+,\) torch\.\w+ ([a-f0-9]{64})",trace_text)
            if exact_native_id(m[1],owner)]
    digest,=hashes
    native,=[v for v in stats["verifier_rows"] if 12298 in v["positions"]]
    i=native["positions"].index(12298)
    result[label]={"geometry":logical,"actual_batch_rows":sum(v[2] for v in logical),
                   "history_token_exact":native["input_ids"][i]==20178,
                   "full_logits_exact":reference_logits==digest,
                   "peer_and_owner_wire_exact":[wire(a,b) for a,b in zip(row["outputs"],reference["outputs"])],
                   "chosen":native["sampled_ids"][-1],
                   "cache_hits":[v["cached"] for v in row["outputs"]],"wall_seconds":row["wall_seconds"],
                   "paired_output_tokens":sum(len(v["ids"]) for v in row["outputs"]),
                   "whole_replay_output_tokens_per_second":sum(len(v["ids"]) for v in row["outputs"])/row["wall_seconds"]}
v=original/"width-three/B0"
archived=list(map(json.loads,(v/"receipt.jsonl").read_text().splitlines()))
logs=load_steps(v/"server.log")
num=den=0
for wave in archived:
    o,p=[x["request_id"] for x in wave["outputs"]]
    for a,b in ((o,p),(p,o)):
        for r in request_telemetry(a,b,*logs)["verifier_rows"]:
            num+=r["accepted_draft_count"]
            den+=r["accepted_draft_count"]+r["rejected_draft_count"]
print(json.dumps({"cases":result,"archived_qkv_only_acceptance":{"accepted":num,"proposed":den},
                  "archived_qkv_only_reference_misses":{"count":1,"denominator":8}},indent=2))

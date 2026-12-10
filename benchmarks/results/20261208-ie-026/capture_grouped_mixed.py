import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4
from run_kv_offload_restore_gate import cached_tokens, request_json

parser = argparse.ArgumentParser(description="Capture paired stock or long-QSA serving requests")
parser.add_argument("output", type=Path)
parser.add_argument("--long", action="store_true")
parser.add_argument("--solo", action="store_true")
args = parser.parse_args()
output = args.output
base = "http://127.0.0.1:18746"
model = "qwen4-amd-mxfp4-smoke"
salt=uuid4().hex
cases=(("focal", "Write C# that implements a deterministic ring buffer. Include edge cases."),
       ("peer", "Return JSON describing a deterministic task scheduler with three examples."))
if args.long:
    from run_serving_capacity import make_prompts

    focal, peer = make_prompts(SimpleNamespace(endpoint=base, model=model, concurrency=2, input_tokens=2164))
    if len(focal) != 2164 or len(peer) != 2164 or focal[:128] == peer[:128]:
        raise ValueError("unexpected grouped prompt geometry or identical peer prefix")
    cases = (("focal", focal), ("peer", peer[:128]))
if args.solo:
    cases = cases[:1]
start=Barrier(len(cases))
def capture(case):
    name,prompt=case
    body=dict(model=model,prompt=prompt,temperature=0,seed=20260823,
              max_tokens=32 if args.long else 128,logprobs=5,return_token_ids=True,cache_salt=f"{salt}-{name}",
              request_id=f"ie026-a11-mixed-{name}")
    if args.long:
        body["ignore_eos"] = True
        body["request_id"] += f"-{salt}"
    start.wait(5)
    result=request_json("POST",base+"/v1/completions",body,timeout=70)
    if cached_tokens(result):
        raise ValueError("unexpected cache hit")
    choice,=result["choices"]
    fields={k:choice[k] for k in ("prompt_token_ids","token_ids","text","finish_reason","logprobs")}
    if not fields["token_ids"] or not fields["logprobs"]:
        raise ValueError("missing completion evidence")
    if args.long and (fields["prompt_token_ids"] != prompt or len(fields["token_ids"]) != 32):
        raise ValueError("grouped request returned mismatched prompt or generated extent")
    return name, fields
with ThreadPoolExecutor(max_workers=len(cases)) as pool:
    results=dict(pool.map(capture,cases))
with output.open("x") as f:
    json.dump(results,f)

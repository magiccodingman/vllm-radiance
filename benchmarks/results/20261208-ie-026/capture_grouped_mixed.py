import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4
from run_kv_offload_restore_gate import cached_tokens, request_json

output=Path(sys.argv[1])
salt=uuid4().hex
cases=(("focal", "Write C# that implements a deterministic ring buffer. Include edge cases."),
       ("peer", "Return JSON describing a deterministic task scheduler with three examples."))
start=Barrier(2)
def capture(case):
    name,prompt=case
    body=dict(model="qwen4-amd-mxfp4-smoke",prompt=prompt,temperature=0,seed=20260823,
              max_tokens=128,logprobs=5,return_token_ids=True,cache_salt=f"{salt}-{name}",
              request_id=f"ie026-a11-mixed-{name}")
    start.wait(5)
    result=request_json("POST","http://127.0.0.1:18746/v1/completions",body,timeout=70)
    if cached_tokens(result):
        raise ValueError("unexpected cache hit")
    choice,=result["choices"]
    fields={k:choice[k] for k in ("prompt_token_ids","token_ids","text","finish_reason","logprobs")}
    if not fields["token_ids"] or not fields["logprobs"]:
        raise ValueError("missing completion evidence")
    return name, fields
with ThreadPoolExecutor(max_workers=2) as pool:
    results=dict(pool.map(capture,cases))
with output.open("x") as f:
    json.dump(results,f)

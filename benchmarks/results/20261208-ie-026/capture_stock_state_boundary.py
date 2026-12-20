import json,sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from run_kv_offload_restore_gate import cached_tokens, request_json
from run_serving_capacity import make_prompts, token_hash

base="http://127.0.0.1:18746"
model="qwen4-amd-mxfp4-smoke"
out=Path(sys.argv[1])
inputs=out.parent/"prompt.json"
if inputs.exists():
    row=json.loads(inputs.read_text())
    prompt=row["ids"]
    assert token_hash(prompt)==row["sha256"]
else:
    prompt,=make_prompts(SimpleNamespace(endpoint=base,model=model,concurrency=1,input_tokens=2164))
    with inputs.open("x") as f:
        json.dump({"ids":prompt,"sha256":token_hash(prompt)},f)
assert len(prompt)==2164
body=dict(model=model,prompt=prompt,temperature=0,seed=20260823,max_tokens=64,
          ignore_eos=True,logprobs=5,return_token_ids=True,cache_salt=uuid4().hex,
          request_id="ie026-a11-mamba-boundary")
response=request_json("POST",base+"/v1/completions",body,timeout=90)
choice,=response["choices"]
assert cached_tokens(response)==0 and choice["prompt_token_ids"]==prompt
assert len(choice["token_ids"])==64 and choice["finish_reason"]=="length"
with out.open("x") as f:
    json.dump({k:choice[k] for k in ("prompt_token_ids","token_ids","text","finish_reason","logprobs")},f)

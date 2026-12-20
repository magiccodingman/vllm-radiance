import json,sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from run_kv_offload_restore_gate import cached_tokens, request_json
from run_serving_capacity import make_prompts, token_hash

r=Path(sys.argv[1])
base="http://127.0.0.1:18746"
model="qwen4-amd-mxfp4-smoke"
full,=make_prompts(SimpleNamespace(endpoint=base, model=model, concurrency=1, input_tokens=2164))
lengths=(64,2016,2056,2164)
wires={n:[] for n in lengths}
fields=("prompt_token_ids","token_ids","text","finish_reason","logprobs")
for trial in range(3):
    for n in (lengths if trial!=1 else lengths[::-1]):
        prompt=full[:n]
        body=dict(model=model,prompt=prompt,temperature=0,seed=20260823,max_tokens=32,
                  ignore_eos=True,logprobs=5,return_token_ids=True,cache_salt=uuid4().hex,
                  request_id=f"ie026-a11-length-{n}-{trial}")
        response=request_json("POST",base+"/v1/completions",body,timeout=90)
        choice,=response["choices"]
        if cached_tokens(response) or choice["prompt_token_ids"]!=prompt or len(choice["token_ids"])!=32:
            raise ValueError("unexpected cache or token extent")
        row={k:choice[k] for k in fields}
        with (r/f"{n}-{trial}.json").open("x") as f:
            json.dump(row,f)
        wires[n].append(row)
summary={}
for n,rows in wires.items():
    comparisons=[]
    for a,b in combinations(rows,2):
        vals=a["logprobs"]["token_logprobs"],b["logprobs"]["token_logprobs"]
        pos=[i for i,(x,y) in enumerate(zip(*vals)) if x!=y]
        comparisons.append(dict(exact_tokens=a["token_ids"]==b["token_ids"],
                                changed_selected=len(pos), first_selected=pos[0] if pos else None,
                                max_abs=max(abs(x-y) for x,y in zip(*vals)),
                                exact_top=a["logprobs"]["top_logprobs"]==b["logprobs"]["top_logprobs"]))
    summary[n]=dict(prompt_sha256=token_hash(full[:n]),pairs=comparisons)
with (r/"summary.json").open("x") as f:
    json.dump(summary,f,indent=2)

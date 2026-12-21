"""Fixed ID quick panel. Each wave measures complete client time."""
import json,time,httpx
from pathlib import Path
p=json.loads((Path(__file__).parent/'prefix.json').read_text())
with httpx.Client(base_url='http://127.0.0.1:18746',timeout=140) as c:
    for size,context,count in [(1,206,1),(1,171,64),(1,171,128),(4,171,128),(8,171,128),(16,171,128),(4,2048,64)]:
        prompts=[(p[:171] if context==171 else (p*((context+205)//206))[:context]) for i in range(size)]
        for i in range(1,size):prompts[i][150]=300+i
        t=time.monotonic()
        r=c.post('/v1/completions',json=dict(model='muse15',prompt=prompts,temperature=0,max_tokens=count,return_token_ids=True,ignore_eos=True))
        duration=time.monotonic()-t
        if r.status_code!=200:raise ValueError(r.text[:600])
        obj=r.json()
        assert len(obj['choices'])==size and obj['usage']['completion_tokens']==count*size
        a=next(x for x in obj['choices'] if x['index']==0)['token_ids']
        print(json.dumps(dict(size=size,context=context,count=count,elapsed=duration,tps=size*count/duration,focal=a)),flush=True)

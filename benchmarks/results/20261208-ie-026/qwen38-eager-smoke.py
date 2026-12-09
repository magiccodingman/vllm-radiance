from hashlib import sha256
import json
from urllib.request import Request, urlopen

base="http://127.0.0.1:18746"
with urlopen(base+"/v1/models",timeout=5) as response:
    assert {x["id"] for x in json.load(response)["data"]}=={"qwen38-ie026"}
def digest(x):return sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
def complete(prompt):
    body=dict(model="qwen38-ie026",prompt=prompt,temperature=0,max_tokens=32,ignore_eos=True,return_token_ids=True)
    request=Request(base+"/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=40) as response:
        out=json.load(response)
    choice,=out["choices"]
    assert len(choice["token_ids"])==32 and choice["finish_reason"]=="length"
    return dict(token_sha256=digest(choice["token_ids"]),text_sha256=digest(choice["text"]),usage=out["usage"])
cases=["The capital of Japan is", "In C#, a generic interface allows"]
results=[]
for prompt in cases:
    a,b=complete(prompt),complete(prompt)
    assert a==b
    results.append(dict(prompt_sha256=digest(prompt),repeat_exact=True,**a))
print(json.dumps(results,indent=2))

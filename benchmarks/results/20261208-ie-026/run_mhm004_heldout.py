"""Matched eager serving receipts with separate exact-check and timing arms."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import time
from urllib.request import Request,urlopen

BASE="http://127.0.0.1:18746"
MODEL="qwen4-fp8-control"
PROMPTS=(
    "In C#, what is the difference between a Task and a thread? Answer in one short paragraph.",
    "Write the body of a C# method that returns the first duplicate in an array. Include time complexity.",
)
LONG=("Consider an append-only event log. A worker writes events with sequence numbers. "
      "Consumers may restart and repeat a record. A transaction commits changes and checkpoint offsets together. "
      "Explain how to verify the idempotency of the handler in C#. ")

def post(path,data,timeout=120):
    return urlopen(Request(BASE+path,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"}),timeout=timeout)

def consume(prompt, mode, num):
    payload=dict(model=MODEL,prompt=prompt,temperature=0,seed=91,max_tokens=32,
                 ignore_eos=True,stream=True,stream_options={"include_usage":True},
                 request_id=f"ie026-mhm-{mode}-{num}")
    start=time.monotonic()
    first=None
    tokens=None
    finish=None
    content=[]
    with post("/v1/completions",payload) as response:
        for line in response:
            if not line.startswith(b"data: "): continue
            body=line.removeprefix(b"data: ").strip()
            if body==b"[DONE]": break
            data=json.loads(body)
            if data.get("usage") is not None: tokens=data["usage"]["completion_tokens"]
            for choice in data.get("choices",[]):
                if choice.get("text"):
                    if first is None: first=time.monotonic()
                    content.append(choice["text"])
                if choice.get("finish_reason"): finish=choice["finish_reason"]
    end=time.monotonic()
    if first is None or tokens!=32 or finish!="length":
        raise ValueError("held-out completion did not produce its declared output length")
    return dict(mode=mode,serial=num,ttft_ms=(first-start)*1e3,wall_ms=(end-start)*1e3,
                output_tps=(tokens-1)/(end-first),output_sha256=sha256("".join(content).encode()).hexdigest(),tokens=tokens)

def main():
    root=Path(sys.argv[1]); cases=[*PROMPTS,LONG*5+"Show three test cases."]
    out=[]
    seq=1
    for i,prompt in enumerate(cases):
        with post("/tokenize",dict(model=MODEL,prompt=prompt,add_special_tokens=False)) as reply:
            tokens=len(json.load(reply)["tokens"])
        if not 0<tokens<=512: raise ValueError("prompt falls outside scope before submitting")
        # Each short held-out gets an independent exact arithmetic check.
        check=None
        if tokens<=128:
            check=consume(prompt,"check",seq);seq+=1
        for mode in ("stock","cert"):
            consume(prompt,mode,seq);seq+=1
        repeats={"stock":[],"cert":[]}
        for modes in (("stock","cert"),("cert","stock"),("stock","cert")):
            for mode in modes:
                repeats[mode].append(consume(prompt,mode,seq));seq+=1
        if any(len({x["output_sha256"] for x in group})!=1 for group in repeats.values()):
            raise ValueError("within-mode held-out replay changed wire text")
        if check is not None and check["output_sha256"]!=repeats["cert"][0]["output_sha256"]:
            raise ValueError("exact-check wire disagrees with certified timing arm")
        out.append(dict(case=i,prompt_tokens=tokens,check=check,repeats=repeats,
                        cross_mode_output_exact=repeats["cert"][0]["output_sha256"]==repeats["stock"][0]["output_sha256"],
                        medians={m:{k:statistics.median(x[k] for x in samples) for k in ("ttft_ms","wall_ms","output_tps")}
                                 for m,samples in repeats.items()}))
        with (root/"serving.json").open("w") as sink: json.dump(out,sink,indent=2)

if __name__=="__main__": main()

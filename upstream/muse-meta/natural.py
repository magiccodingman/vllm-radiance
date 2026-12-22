"""Short agent tasks without forced generation. Do not execute generated code."""
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
import httpx

tasks = [
    ("patch", "Bug in Python: def last(xs): return xs[len(xs)]. Return only a replacement function last, use a negative index, return None for empty input."),
    ("json", 'Return only a JSON object with keys "region" and "retry_ms" for this log: region=west backoff=1.5s. Use integer milliseconds.'),
    ("tool", "Look up ticket BUG-412 using the get_ticket tool now."),
    ("follow", "What was the failing component? Answer with just the component name."),
]
tool = {"type": "function", "function": {"name": "get_ticket", "description": "Fetch issue", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}


async def ask(c, name, prompt):
    history = [] if name != "follow" else [
        {"role": "user", "content": "Summarize: build 453 failed at component sqlite_adapter due to missing lib."},
        {"role": "assistant", "content": "Build 453 failed because sqlite_adapter was missing a library."}]
    body = dict(model="muse15", temperature=0, reasoning_effort="low", max_tokens=1024,
                messages=history + [{"role": "user", "content": prompt}])
    if name == "tool":
        body["tools"] = [tool]
    start = time.monotonic()
    res = await c.post("/v1/chat/completions", json=body)
    elapsed = time.monotonic() - start
    res.raise_for_status()
    result = res.json()
    choice = result["choices"][0]
    msg = choice["message"]
    s = (msg.get("content") or "").strip()
    try:
        if name == "json":
            ok = json.loads(s) == {"region": "west", "retry_ms": 1500}
        elif name == "tool":
            f = msg["tool_calls"][0]["function"]
            ok = f["name"] == "get_ticket" and json.loads(f["arguments"]) == {"id": "BUG-412"}
        elif name == "patch":
            ok = "def last(" in s and "[-1]" in s and "None" in s
        else:
            ok = s.strip("` .") == "sqlite_adapter"
    except (IndexError, KeyError, TypeError, ValueError):
        ok = False
    return dict(task=name, seconds=elapsed, finish=choice["finish_reason"], matched=ok,
                tokens=result["usage"]["completion_tokens"], content_sha256=hashlib.sha256(s.encode()).hexdigest())


async def run():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18746", timeout=90) as c:
        with (Path(sys.argv[1]) / "natural.jsonl").open("x") as out:
            batches = [[t] for t in tasks] + [tasks]
            if "--queue" in sys.argv:
                batches = [
                    [(name, f"[Session {wave}-{i}] {prompt}")
                     for i in range(8) for name, prompt in tasks] for wave in range(2)
                ]
            for batch in batches:
                start = time.monotonic()
                rows = await asyncio.gather(*(ask(c, *t) for t in batch))
                print(json.dumps(dict(elapsed=time.monotonic()-start, rows=rows)), file=out, flush=True)


if __name__ == "__main__":
    asyncio.run(run())

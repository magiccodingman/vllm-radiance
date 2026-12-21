"""Bounded Muse comparison. Only sends synthetic fixtures to local research ports."""
import asyncio
import base64
import hashlib
import json
import struct
import sys
import time
import zlib
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "upstream/iqr-preview"))
from api_probe import CODE
from mix import JOBS
from workload import describe

MODEL = "muse15"
CLOCK = time.perf_counter


def emit(**row):
    print(json.dumps(row), flush=True)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


async def metrics(client):
    response = (await client.get("/metrics")).raise_for_status()
    return {line.split("{")[0].split()[0]: float(line.split()[-1])
            for line in response.text.splitlines() if line.startswith((
                "vllm:num_requests_", "vllm:kv_cache_usage_perc",
                "radiance:kv_cache_max_", "radiance:draft_tokens_total",
                "radiance:draft_accepted_total", "vllm:prefix_cache_hits_total",
                "vllm:num_preemptions_total"))}


async def stream(client, prompt, count, epoch):
    raw = isinstance(prompt, list)
    body = dict(model=MODEL, max_tokens=count, temperature=0, stream=True,
                stream_options={"include_usage": True})
    if raw:
        body.update(prompt=prompt, ignore_eos=True)
    else:
        body.update(messages=[dict(role="user", content=prompt)], reasoning_effort="none")
    times, text = [], []
    usage = finish = None
    done = False
    async with client.stream("POST", "/v1/" + ("" if raw else "chat/") + "completions",
                             json=body) as response:
        if response.status_code != 200:
            raise ValueError((await response.aread())[:350])
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            val = line[5:].strip()
            if val == "[DONE]":
                done = True
                break
            item = json.loads(val)
            if "error" in item:
                raise ValueError(str(item["error"])[:250])
            usage = item.get("usage") or usage
            for choice in item.get("choices", []):
                delta = choice.get("delta", {})
                part = choice.get("text") or delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if part:
                    text.append(part)
                    times.append(CLOCK() - epoch)
                finish = choice.get("finish_reason") or finish
    end = CLOCK() - epoch
    if not (done and text and finish and usage and usage["completion_tokens"]):
        raise RuntimeError((done, len(text), finish, usage))
    if raw and (usage["completion_tokens"] != count or usage["prompt_tokens"] != len(prompt)):
        raise ValueError((len(prompt), count, usage))
    return dict(usage=usage, finish=finish, first=times[0], end=end,
                decode_tps=(usage["completion_tokens"] - 1) / (end - times[0]),
                longest_gap_ms=max((1000*(b-a) for a,b in zip(times,times[1:])), default=None),
                gap_ms=describe([1000*(b-a) for a,b in zip(times,times[1:])]),
                sha256=digest("".join(text)))


async def wave(clients, label, prompts, count):
    clients = clients[:len(prompts)]
    async def snapshot():
        return await asyncio.gather(*(metrics(c) for c in clients))
    before = await snapshot()
    samples = [before]
    start = CLOCK()
    batch = asyncio.gather(*(stream(clients[i % len(clients)], p, count, start)
                             for i, p in enumerate(prompts)))
    while not batch.done():
        if not (await asyncio.wait([batch], timeout=0.2))[0]:
            samples.append(await snapshot())
    rows = await batch
    wall = max(r["end"] for r in rows)
    after = await snapshot()
    def total(s, key):
        return sum(c[key] for c in s)
    delta = {k: total(after, k) - total(before, k) for k in before[0] if k.endswith("_total")}
    peak = {k:max(total(s, k) for s in samples) for k in before[0] if k.startswith("vllm:num_requests_")}
    peak["kv"] = max(c.get("vllm:kv_cache_usage_perc",0) for s in samples for c in s)
    emit(name=label, submitted=len(rows), wall=wall, rows=rows,
         tps=sum(x["usage"]["completion_tokens"] for x in rows)/wall,
         ttft=describe([r["first"] for r in rows]), decode=describe([r["decode_tps"] for r in rows]),
         overlap=max(0,min(x["end"] for x in rows)-max(x["first"] for x in rows)),
         peak=peak, delta=delta)
    return delta


def image_url():
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))
    head = struct.pack(">IIBBBBB",256,128,8,2,0,0,0)
    pixels = (b"\0"+bytes((255,0,0))*128+bytes((0,0,255))*128)*128
    png = b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",head)+chunk(b"IDAT",zlib.compress(pixels))+chunk(b"IEND",b"")
    return "data:image/png;base64,"+base64.b64encode(png).decode()


async def functional(c):
    schema = {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":False}
    for label, text, options in [
        ("reason","Calculate 37 times 23. End with the product.",dict(reasoning_effort="medium")),
        ("structured","Return the city Paris.",dict(response_format=dict(type="json_schema",
            json_schema=dict(name="city",strict=True,schema=schema)))),
        ("tool","Call get_weather for Paris.",dict(tools=[dict(type="function",
            function=dict(name="get_weather",description="Weather by city",parameters=schema))],tool_choice="required")),
        ("vision",[dict(type="image_url",image_url=dict(url=image_url())),
                   dict(type="text",text="Name the colors of the left and right halves, in order.")],{}),
        ("retrieval","Find the release code. "+("Log entry complete. "*750)+" Release code is FQ7624. "+
         ("Another line of logs. "*750)+" Return only the release code.",{})]:
        body = dict(model=MODEL,messages=[dict(role="user",content=text)],max_tokens=512,
                    temperature=0,reasoning_effort="none")
        body.update(options)
        r = await c.post("/v1/chat/completions",json=body)
        if r.status_code != 200:
            emit(name=label,error=r.status_code,detail=r.text[:250])
            continue
        a = r.json()["choices"][0]
        msg = a["message"]
        emit(name=label,answer=(msg.get("content") or "")[:350],tool=msg.get("tool_calls"),
             reasoning=bool(msg.get("reasoning_content") or msg.get("reasoning")),finish=a["finish_reason"])


async def capacity(clients, spec):
    # Each independent request starts differently. Use ordinary vocabulary
    # IDs to control length exactly, without tokenizing on the server.
    import random
    mode, total, n, count = spec.split("-")
    total, n, count = map(int,(total,n,count))
    length = total-count
    if mode not in ("fresh","reuse") or n<1 or length<1024 or count<2:
        raise ValueError(spec)
    rng = random.Random("muse15-"+spec)
    def fixture(size):
        return rng.choices(range(1500,20000),k=size)
    common = fixture(length-768) if mode=="reuse" else []
    if common:
        if len(clients)>1:
            raise ValueError("prime one engine only")
        await wave(clients,"prime-"+spec,[common],2)
    prompts=[common+fixture(length-len(common)) for i in range(n)]
    if len({tuple(x[-64:]) for x in prompts})!=n:
        raise RuntimeError("duplicate prompt")
    delta=await wave(clients,spec,prompts,count)
    if mode=="fresh" and delta.get("vllm:prefix_cache_hits_total",0):
        raise ValueError("unexpected prefix reuse")


def valid_tool(msg, city):
    calls=msg.get("tool_calls") or []
    if len(calls)!=1:
        return False
    try:
        fn=calls[0]["function"]
        return (fn["name"]=="get_weather" and json.loads(fn["arguments"])=={"city":city}
                and "<|" not in (msg.get("content") or ""))
    except (KeyError, ValueError, TypeError):
        return False


async def agent(c, single=False, policy="default"):
    schema = dict(type="object",properties=dict(city=dict(type="string")),
                  required=["city"],additionalProperties=False)
    tools=[dict(type="function",function=dict(name="get_weather",description="Weather by city",parameters=schema))]
    cases = [
        ("none","required","Paris"),("none","auto","Dublin"),("medium","required","Madrid"),
        ("none",dict(type="function",function=dict(name="get_weather")),"Tokyo")]
    if single:
        cases += [("none","required","Berlin"),("none","auto","Oslo")]
    for mode,choice,city in cases:
        prompt = [dict(role="user", content=f"Call get_weather for {city}.")]
        if policy == "explicit":
            prompt.insert(0, dict(role="system", content=(
                "Issue exactly one call to the requested tool. Use only the supplied schema. "
                "Do not show examples or repeat the call. Wait for the tool result.")))
        elif policy == "low":
            mode = "low"
        r=await c.post("/v1/chat/completions",json=dict(model=MODEL,
           messages=prompt,
           tools=tools,tool_choice=choice,max_tokens=512,temperature=0,reasoning_effort=mode,
           **({"parallel_tool_calls":False} if single else {})))
        response = r.json()["choices"][0] if r.status_code == 200 else {}
        msg = response.get("message", {})
        finish = response.get("finish_reason")
        emit(name="single-call" if single else "call", policy=policy, mode=mode, choice=choice,
             city=city, status=r.status_code, finish=finish,
             passed=valid_tool(msg,city) and finish=="tool_calls",
             calls=[x["function"] for x in msg.get("tool_calls") or []],leak="<|" in (msg.get("content") or ""))
    r=await c.post("/v1/chat/completions",json=dict(model=MODEL,messages=[dict(role="user",
        content="In C#, what does Console.WriteLine((-7 / 3, -7 % 3)); print? Reply with the exact output only.")],
        max_tokens=256,temperature=0,reasoning_effort="none"))
    answer=r.raise_for_status().json()["choices"][0]["message"]["content"]
    emit(name="csharp",answer=answer[:150],passed=answer.strip()=="(-2, -1)")


def exact_call(choice, name, expected):
    """Reject an entire malformed turn. Never select the first of duplicate calls."""
    msg = choice.get("message") or {}
    calls = msg.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    if choice.get("finish_reason") != "tool_calls":
        return False
    if msg.get("content") not in (None, ""):
        return False
    try:
        call = calls[0]
        fn = call["function"]
        args = json.loads(fn["arguments"], object_pairs_hook=unique_fields)
        return (call.get("type") == "function" and bool(call.get("id"))
                and fn["name"] == name and isinstance(args, dict)
                and args.keys() == expected.keys()
                and all(type(args[k]) is type(v) and args[k] == v for k, v in expected.items()))
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def unique_fields(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate argument")
    return obj


async def contracts(client, effort):
    """Mock read-only calls with nested protocol checks. No actual tool runs."""
    async def probe(index):
        name, args, ask = [
            ("inspect_build", dict(project="river", build=492), "Use inspect_build for project river, build 492."),
            ("read_file", dict(path="src/Queue.cs", line=71), "Call read_file on src/Queue.cs at line 71."),
            ("get_ticket", dict(key="RX-4709"), "Use get_ticket for RX-4709."),
            ("find_symbol", dict(symbol="TryParse", exact=True), "Call find_symbol for TryParse with exact set to true."),
        ][index]
        schema = dict(type="object", additionalProperties=False, required=list(args),
                      properties={k:dict(type={str:"string", int:"integer", bool:"boolean"}[type(v)]) for k,v in args.items()})
        tool = dict(type="function", function=dict(name=name, description="Read project data", parameters=schema))
        choice = ("auto", "required", {"type":"function","function":{"name":name}}, "auto")[index]
        start = CLOCK()
        r = await client.post("/v1/chat/completions", json=dict(model=MODEL, messages=[dict(role="user",content=ask)],
            tools=[tool], tool_choice=choice, temperature=0, parallel_tool_calls=False,
            reasoning_effort=effort, max_tokens=512))
        result = r.json()["choices"][0] if r.status_code==200 else {}
        msg = result.get("message") or {}
        emit(name="contract", effort=effort, tool=name, passed=exact_call(result,name,args),
             status=r.status_code, finish=result.get("finish_reason"), calls=msg.get("tool_calls"),
             content=(msg.get("content") or "")[:100], wall=CLOCK()-start)
    await asyncio.gather(*(probe(i) for i in range(4)))


async def mixed(client):
    """An interactive chat during a large ingestion and short new jobs."""
    import random
    rng = random.Random(41726)
    long = rng.choices(range(1500, 20000), k=32768)
    # Start an existing stream before the new prefill arrives.
    async def offset(delay, prompt, count):
        await asyncio.sleep(delay)
        sent = CLOCK()
        row = await stream(client, prompt, count, sent)
        row.update(offset=sent-start)
        return row
    start = CLOCK()
    rows = await asyncio.gather(offset(0, JOBS[0], 1024), offset(.4, long, 256),
                                *(offset(1, prompt, 192) for prompt in JOBS[1:5]))
    wall = max(r["offset"]+r["end"] for r in rows)
    emit(name="mixed", requests=rows, wall=wall,
         rate=sum(r["usage"]["completion_tokens"] for r in rows)/wall,
         new_first=describe([r["first"] for r in rows[2:]]))


def make_log(lines):
    """A single target embedded between numbered CI records."""
    if lines < 4:
        raise ValueError(lines)
    entries = [f"Build {i}: completed tests, all passed.\n" for i in range(lines)]
    entries[lines // 3] = "Staging rollback ticket is RX-4709.\n"
    return ("Review this build history for a staging rollback ticket.\n" +
            "".join(entries) + "Return only the staging rollback ticket ID.")


async def needle(client, lines):
    start = CLOCK()
    r = await client.post("/v1/chat/completions", json=dict(
        model=MODEL, temperature=0, max_tokens=64, reasoning_effort="none",
        messages=[dict(role="user", content=make_log(lines))]))
    item = r.raise_for_status().json()
    a = item["choices"][0]
    answer = a["message"].get("content") or ""
    emit(name=f"needle-{lines}", wall=CLOCK()-start, usage=item["usage"],
         answer=answer[:120], passed=answer.strip()=="RX-4709" and a["finish_reason"]=="stop")


async def main(tasks, pair):
    async with AsyncExitStack() as stack:
        ports = [18746,18747] if pair else [18746]
        clients = [await stack.enter_async_context(httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",timeout=600,trust_env=False)) for port in ports]
        for c in clients:
            models = (await c.get("/v1/models")).raise_for_status().json()["data"]
            assert [x["id"] for x in models] == [MODEL]
            emit(name="server",metrics=await metrics(c))
        await wave(clients,"warm",[CODE]*len(clients),48)
        for task in tasks:
            if task=="smoke":
                await functional(clients[0])
            elif task.startswith("contracts-"):
                await contracts(clients[0], task.split("-")[1])
            elif task in ("explicit", "low"):
                await agent(clients[0], single=True, policy=task)
            elif task=="single-tool":
                await agent(clients[0], single=True)
            elif task=="agent":
                await agent(clients[0])
            elif task.startswith("needle-"):
                await needle(clients[0], int(task.split("-")[1]))
            elif task=="mixed":
                await mixed(clients[0])
            elif task=="solo":
                await wave(clients,task,[CODE],512)
            elif task.startswith("c"):
                n, _, limit = task[1:].partition("-")
                n=int(n)
                prompts=[JOBS[i%len(JOBS)] + (f" Case {i}." if i>=len(JOBS) else "") for i in range(n)]
                await wave(clients,task,prompts,int(limit or 192))
            else:
                await capacity(clients,task)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[2:],sys.argv[1]=="pair"))

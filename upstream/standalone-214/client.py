"""Private loopback qualification client for the 2.14 upgrade. See README for inputs."""

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

profile = sys.argv[1]
nb = profile.startswith("nanbeige")
base = "nanbeige" if nb else "muse15"
root = Path(os.environ["RAD_TOKENIZER_ROOT"])
tok = Tokenizer.from_file(
    str(
        root
        / ("Nanbeige4.3-3B-2840e39d" if nb else "Muse-Glimmer-1.5-30B-INT4-a40eef96")
        / "tokenizer.json"
    )
)
clock = time.monotonic


def emit(**kw):
    print(json.dumps(kw), flush=True)


def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def history(i, m, rep):
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    task = [
        "Write Python code for a cache, including 10 tests.",
        "Summarize key risks in this shipping plan with a checklist.",
        "Design the SQL schema and queries for this ledger.",
        "Explain scheduling and provide detailed examples.",
    ][i % 4]
    a = enc(f"<|im_start|>user\nTrial {rep} Thread {i}. Project notes:\n")
    b = enc(
        "\n"
        + task
        + " Provide details.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    z = enc(
        "".join(
            f"Order {j + i * 125} requires {11 * j % 97} packages delivered to depot {j % 11} on route {j % 53}. Reconcile the manifest with tracking records.\n"
            for j in range(m // 20 + 5)
        )
    )
    result = a + z[: m - len(a) - len(b)] + b
    assert len(result) == m
    return result


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        trust_env=False,
        timeout=650,
    ) as h:

        async def post(route, **kw):
            r = await h.post("/v1/" + route, json=kw)
            if not r.is_success:
                raise ValueError(r.status_code, r.text[:250])
            return r

        async def probe(name="", i=0):
            r = await post(
                "completions",
                model=base + (":" + name if name else ""),
                prompt=history(i, 192, 70),
                max_tokens=1,
                temperature=0,
                return_token_ids=True,
                logprobs=5,
            )
            c = r.json()["choices"][0]
            return [c.get("token_ids"), c["logprobs"]["content"][0]["top_logprobs"]]

        async def change(name, load):
            t = clock()
            await post(
                ("load" if load else "unload") + "_lora_adapter",
                lora_name=name,
                **({"lora_path": "/adapters/" + name} if load else {}),
            )
            emit(load=load, name=name, ms=1000 * (clock() - t))

        if sys.argv[2:] in (["continuations"], ["heldout"], ["wide"], ["fan"]):
            from continuations import fan_waves, waves, wide_waves

            fan = sys.argv[2:] == ["fan"]
            wide = sys.argv[2:] == ["wide"]

            heldout = sys.argv[2] == "heldout"

            async def generate(i, length):
                if fan:
                    length += 17 * (i % 4)
                x = history(i, length, 147 if heldout else 70)
                r = await post(
                    "completions",
                    model=base,
                    prompt=x,
                    max_tokens=24 if wide else 96,
                    temperature=0,
                    return_token_ids=True,
                    logprobs=5,
                    ignore_eos=True,
                )
                c = r.json()["choices"][0]
                top = [
                    [[z["id"], z["logprob"]] for z in a["top_logprobs"]]
                    for a in c["logprobs"]["content"]
                ]
                return dict(i=i, length=length, ids=c["token_ids"], top=top)

            schedule = fan_waves() if fan else wide_waves() if wide else waves(heldout)
            for length, order in schedule:
                emit(
                    order=order,
                    results=await asyncio.gather(*(generate(i, length) for i in order)),
                )
            return
        if sys.argv[2:] == ["fixed"]:
            for length in (192, 2304):

                async def forced(i):
                    prompt = history(i, length, 70)
                    r = await post(
                        "completions",
                        model=base,
                        prompt=prompt,
                        max_tokens=1,
                        temperature=0,
                        return_token_ids=True,
                        logprobs=5,
                    )
                    choice = r.json()["choices"][0]
                    return dict(
                        input=digest(prompt),
                        ids=choice["token_ids"],
                        scores=choice["logprobs"]["content"][0]["top_logprobs"],
                    )

                for order in ([0], [0], [0, 1, 2, 3], [3, 2, 1, 0], [0, 5, 6, 7]):
                    emit(
                        length=length,
                        order=order,
                        probes=await asyncio.gather(*(forced(i) for i in order)),
                    )
            return
        if profile.endswith("slots"):
            names = ["cr020-003"] if nb else ["plus", "minus"]
            for rep in range(2):
                emit(rep=rep, name="", scores=[await probe("", i) for i in range(3)])
                for name in names:
                    await change(name, True)
                    emit(
                        rep=rep,
                        name=name,
                        scores=[await probe(name, i) for i in range(3)],
                    )
                for order in [[""] + names, names[::-1] + [""]]:
                    emit(
                        rep=rep,
                        order=order,
                        mixed=await asyncio.gather(*(probe(n) for n in order)),
                    )
                for name in names:
                    await change(name, False)
            if len(sys.argv) == 2:
                return
            await change(names[0], True)
        model = base + (":" + names[0] if profile.endswith("slots") else "")
        clients = [h]
        if os.getenv("PAIR") == "1":
            clients.append(
                httpx.AsyncClient(
                    base_url="http://127.0.0.1:19884",
                    headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
                    trust_env=False,
                    timeout=650,
                )
            )

        async def counts():
            m = "\n".join([(await h.get("/metrics")).text for h in clients])
            return [
                sum(
                    float(l.split()[-1])
                    for l in m.splitlines()
                    if l.startswith("radiance:draft_" + name + "_total{")
                )
                for name in ("tokens", "accepted")
            ]

        async def one(x, n, start, h, alias=model):
            a = []
            ids = []
            usage = None
            async with h.stream(
                "POST",
                "/v1/completions",
                json={
                    "model": alias,
                    "prompt": x,
                    "max_tokens": n,
                    "temperature": 0,
                    "stream": True,
                    "return_token_ids": True,
                    "ignore_eos": True,
                    "stream_options": {"include_usage": True},
                },
            ) as r:
                if not r.is_success:
                    raise ValueError((await r.aread())[:300])
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or "[DONE]" in line:
                        continue
                    event = json.loads(line[5:])
                    if event.get("usage"):
                        usage = event["usage"]
                    for ch in event["choices"]:
                        z = ch.get("token_ids", [])
                        ids.extend(z)
                        a.extend([clock() - start] * len(z))
            assert len(a) == n == usage["completion_tokens"] and usage[
                "prompt_tokens"
            ] == len(x)
            return dict(
                **({"ids": ids} if n <= 128 else {}),
                first=a[0],
                elapsed=clock() - start,
                decode=sum(t > a[0] for t in a) / (a[-1] - a[0]),
                digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                cache=usage["prompt_tokens_details"]["cached_tokens"],
            )

        for target in clients:
            await one(history(0, 256, 0), 32, clock(), target)
        if sys.argv[2:] == ["fleet"]:
            assert "-fleet-" in profile
            for tag, aliases in (
                ("base", [base]),
                ("switch", ["trial535"]),
                ("warm", ["trial535"]),
                ("paired", [base, "trial535"] * 2),
                ("reverse", ["trial535", base] * 2),
                ("restore", [base]),
            ):
                # Same per-alias prompts irrespective of submission order.
                xs = [history(i // 2, 512, 51) for i in range(len(aliases))]
                start = clock()
                rows = await asyncio.gather(
                    *(one(x, 128, start, h, name) for x, name in zip(xs, aliases))
                )
                wall = clock() - start
                for row in rows:
                    row.pop("ids", None)
                emit(
                    label=tag,
                    aliases=aliases,
                    input=digest(xs),
                    wall=wall,
                    aggregate_tps=len(xs) * 128 / wall,
                    rows=rows,
                )
            return
        for spec in sys.argv[2:]:
            c, m, n, rep = map(int, spec.split(","))
            xs = [history(i, m, rep) for i in range(c)]
            before = await counts()
            start = clock()
            rows = await asyncio.gather(
                *(one(x, n, start, clients[i % len(clients)]) for i, x in enumerate(xs))
            )
            wall = clock() - start
            delta = [a - b for a, b in zip(await counts(), before)]
            for row in rows:
                row.pop("ids", None)
            emit(
                spec=spec,
                input=digest(xs),
                tps=c * n / wall,
                wall=wall,
                draft=delta,
                rows=rows,
            )

        for target in clients[1:]:
            await target.aclose()


asyncio.run(main())

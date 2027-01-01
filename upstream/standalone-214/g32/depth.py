"""Synthetic nested workspace. Independent new seed. Not official RULER."""

import asyncio
import hashlib
import json
import os
import random
import re
import statistics
import time

import httpx
import ladder as la

import long_agents as lab
import warm_agents as wa

enc = la.enc
out = lab.out


def cases(seed):
    rng = random.Random(seed)

    def branch(k, i):
        return f"Lot {k}-{i}"

    last = []
    for k, ids, qs in la.suite(seed, 1024):
        if k < 128:
            continue
        items = []
        codes = list(map(str, rng.sample(range(100000, 999999), 100)))
        ids[: len(last)] = last

        def add(depth, msg):
            items.append(
                (
                    len(last) + int(depth * (len(ids) - len(last) - 2048)),
                    enc("\n" + msg + "\n"),
                )
            )

        start = 0.04
        vs = codes[:10]
        for i, v in enumerate(vs):
            d = start + i * 0.1
            add(
                d,
                f"{branch(k, i)} has a registry number of {v}. Audit {k} records entry {codes[10 + i]}.",
            )
            add(
                d + 0.007, f"{branch(k, i)}-backup has registry number {codes[20 + i]}."
            )
            add(d + 0.018, f"Link tag_{codes[30 + i]} points to tag_{codes[31 + i]}.")
        add(0.981, f"Terminal tag_{codes[40]} has access code {codes[41]}.")
        for i in [0, 4, 9]:
            qs.append(
                (
                    f"lot{i}",
                    f"Give the registry number for {branch(k, i)} (primary, not backup).",
                    vs[i],
                )
            )
        for m in [3, 6, 10]:
            qs.append(
                (
                    f"audit{m}",
                    f"List the first {m} entry numbers recorded by Audit {k} in chronological order.",
                    " ".join(codes[10 : 10 + m]),
                )
            )
        for m in [4, 8]:
            qs.append(
                (
                    f"hops{m}",
                    f"Follow {m} links from tag_{codes[40 - m]} and give the terminal access code.",
                    codes[41],
                )
            )
        for p, x in sorted(items, reverse=True):
            ids[p : p + len(x)] = x
        last = ids[:-2048]
        yield k, last, qs


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=7200,
        trust_env=False,
    ) as client:
        for k, ids, qs in cases(971):
            for kind, q, gold in qs:
                p = ids + enc(
                    "\nEnd of log. "
                    + q
                    + " Reply with the requested values only, separated by spaces. No commentary.<|eot|><|start|>assistant to=user<|message|>"
                )
                t = time.monotonic()
                r = await client.post(
                    "/v1/completions",
                    json=dict(model="muse15", prompt=p, max_tokens=96, temperature=0),
                )
                r.raise_for_status()
                j = r.json()
                txt = j["choices"][0]["text"].strip()
                norm = " ".join(re.findall(r"\d+|YES|NO|UNKNOWN", txt.upper()))
                d = dict(
                    k=k,
                    kind=kind,
                    gold=gold,
                    reply=txt,
                    exact=txt == gold,
                    values=norm == gold,
                    hash=hashlib.sha256(json.dumps(p).encode()).hexdigest(),
                    elapsed=time.monotonic() - t,
                    timings=j["timings"],
                )
                assert j["usage"]["prompt_tokens"] == len(p)
                with (out / "quality.jsonl").open("a") as f:
                    print(json.dumps(d), file=f)
                print(
                    k,
                    kind,
                    d["values"],
                    round(d["elapsed"], 2),
                    j["timings"]["cache_n"],
                    flush=True,
                )
            if os.getenv("NO_WAVES"):
                continue
            for c in [4, 8, 16, 32]:
                ps = [wa.extend(ids, [], i, k + c, 157) for i in range(c)]
                tag = f"fork{k}"
                t = time.monotonic()
                await lab.wave(client, ps, 156, tag)
                sec = time.monotonic() - t
                rr = [
                    json.loads((out / f"{c}-{tag}.{i}.json").read_text())
                    for i in range(c)
                ]
                assert all(
                    len(r["tokens"]) == 156 and r["finish"] == "length" for r in rr
                )
                hits = [
                    r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rr
                ]
                ttft = sorted(r["arrivals"][0] for r in rr)
                row = dict(
                    c=c,
                    k=k,
                    elapsed=sec,
                    tps=c * 156 / sec,
                    prompt=sum(map(len, ps)),
                    hits=sum(hits),
                    minimum=min(hits),
                    ttft=statistics.median(ttft),
                    ttft95=ttft[int(c * 0.95)],
                    gen=156,
                )
                with (out / "score.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                print(row, flush=True)


if __name__ == "__main__":
    asyncio.run(main())

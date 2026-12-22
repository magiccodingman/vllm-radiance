"""Cold streaming benchmarks, repeated and grouped fixed-token checks."""

import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

from cases import make

d = Path(sys.argv[1])
mode = (d / "tasks").read_text().strip()
tok = Tokenizer.from_file(str(d.parent / "tokenizer.json"))
prompts = make(tok)
clock = time.monotonic
base = "http://127.0.0.1:18746"


async def run():
    async with httpx.AsyncClient(base_url=base, timeout=180, trust_env=False) as h:

        async def complete(x, n=32, **opts):
            r = await h.post(
                "/v1/completions",
                json=dict(
                    model="nanbeige",
                    prompt=x,
                    max_tokens=n,
                    temperature=0,
                    return_token_ids=True,
                    **opts,
                ),
            )
            if not r.is_success:
                raise ValueError(r.status_code, r.text[:400])
            return r.json()["choices"]

        async def counts():
            m = (await h.get("/metrics")).text
            return [
                sum(
                    float(l.split()[-1])
                    for l in m.splitlines()
                    if l.startswith("radiance:draft_" + name + "_total{")
                )
                for name in ("tokens", "accepted", "gated_steps", "acc_gated_steps")
            ]

        async def one(x, n, start):
            a = []
            ids = []
            usage = None
            async with h.stream(
                "POST",
                "/v1/completions",
                json=dict(
                    model="nanbeige",
                    prompt=x,
                    max_tokens=n,
                    temperature=0,
                    stream=True,
                    return_token_ids=True,
                    ignore_eos=True,
                    stream_options={"include_usage": True},
                ),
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
                **({"ids": ids} if mode == "audit" else {}),
                first=a[0],
                elapsed=clock() - start,
                decode=sum(t > a[0] for t in a) / (a[-1] - a[0]),
                digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                cache=usage["prompt_tokens_details"]["cached_tokens"],
            )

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

        async def wave(c, m, n, rep):
            xs = [
                history(
                    i,
                    m,
                    rep + (10 if m == 8192 and c == 4 else 20 if m == 32768 else 0),
                )
                for i in range(c)
            ]
            before = await counts()
            start = clock()
            rows = await asyncio.gather(*(one(x, n, start) for x in xs))
            assert all(row["cache"] == 0 for row in rows)
            seconds = clock() - start
            after = await counts()
            rec = dict(
                c=c,
                input=m,
                output=n,
                trial=rep,
                wall_tps=c * n / seconds,
                seconds=seconds,
                median_decode=statistics.median(x["decode"] for x in rows),
                ttft=statistics.median(x["first"] for x in rows),
                draft=after[0] - before[0],
                accepted=after[1] - before[1],
                gated=after[2] - before[2],
                acc_gated=after[3] - before[3],
                rows=rows,
            )
            print(json.dumps(rec), flush=True)

        if mode.startswith("["):
            await wave(1, 512, 24, -1)
            for m, c, n, reps in json.loads(mode):
                for rep in range(reps):
                    await wave(c, m, n, rep)
            return
        if mode == "audit":
            saved = []
            for rep in range(3):
                x = history(0, 512, rep)
                values = []
                for _ in range(2):
                    before = await counts()
                    v = await one(x, 128, clock())
                    after = await counts()
                    v["draft"] = after[0] - before[0]
                    values.append(v)
                arm = int(d.name[1:])
                ref = arm - arm % 3
                row = dict(trial=rep, runs=values)
                if arm != ref:
                    from compare import mismatches

                    a = json.loads((d.parent / f"a{ref}/audit.json").read_text())[rep][
                        "runs"
                    ][0]["ids"]
                    b = values[0]["ids"]
                    diff = next(mismatches([a], [b]), None)
                    if diff:
                        j = diff["position"]
                        z = (await complete(x + a[:j], 1, logprobs=5, ignore_eos=True))[
                            0
                        ]
                        row.update(
                            position=j,
                            top=z["logprobs"]["content"][0]["top_logprobs"],
                            target=a[j],
                            drafted=b[j],
                        )
                saved.append(row)
                (d / "audit.json").write_text(json.dumps(saved, allow_nan=False))
            return

        if mode not in ("bench", "resume"):
            check = {}
            for key in ("solo", "repeat", "batch", "reverse"):
                if key in ("solo", "repeat"):
                    rows = [(await complete(x))[0] for x in prompts]
                else:
                    rows = sorted(
                        await complete(prompts if key == "batch" else prompts[::-1]),
                        key=lambda x: x["index"],
                    )
                    if key == "reverse":
                        rows.reverse()
                check[key] = [x["token_ids"] for x in rows]
                (d / "check.json").write_text(json.dumps(check))
            forced = {}
            for i, j in [(3, 12), (3, 13), (4, 5)]:
                same = prompts[i] + check["solo"][i][:j]
                if len(same) < len(prompts[i]) + j:
                    continue
                peers = prompts.copy()
                peers[i] = same

                def top5(ch):
                    return ch["logprobs"]["content"][0]["top_logprobs"]

                forced[str((i, j))] = [
                    top5((await complete(same, 1, logprobs=5))[0]),
                    top5(
                        next(
                            a
                            for a in await complete(peers, 1, logprobs=5)
                            if a["index"] == i
                        )
                    ),
                ]
            (d / "forced.json").write_text(json.dumps(forced, allow_nan=False))
            from compare import mismatches

            comparisons = dict(
                batch=check["batch"], repeat=check["repeat"], reverse=check["reverse"]
            )
            plan = json.loads((d.parent / "plan").read_text())
            lane = int(d.name[1:])
            for i, arm in enumerate(plan[:lane]):
                if (
                    arm[:2] == plan[lane][:2]
                    and not arm[2]
                    and arm[4] not in ("audit", "bench", "resume")
                ):
                    comparisons["target"] = json.loads(
                        (d.parent / f"a{i}/check.json").read_text()
                    )["solo"]
            diffs = {}
            replay = {}
            for k, b in comparisons.items():
                diffs[k] = list(mismatches(check["solo"], b))
                for z in diffs[k]:
                    i, j = z["prompt"], z["position"]
                    if (i, j) in replay:
                        continue
                    try:
                        replay[i, j] = (
                            await complete(
                                prompts[i] + check["solo"][i][:j], 1, logprobs=5
                            )
                        )[0]
                    except ValueError as err:
                        replay[i, j] = str(err)
            (d / "diff.json").write_text(
                json.dumps(
                    dict(diffs=diffs, replay={str(k): v for k, v in replay.items()})
                )
            )
            try:
                top = [(await complete(x, 1, logprobs=5))[0] for x in prompts]
                (d / "top.json").write_text(json.dumps(top, allow_nan=False))
            except ValueError as err:
                (d / "logprob.error").write_text(str(err))
            r = await h.post(
                "/v1/chat/completions",
                json=dict(
                    model="nanbeige",
                    messages=[
                        dict(
                            role="user",
                            content="What is 6 times 7? Answer with digits only.",
                        )
                    ],
                    temperature=0,
                    max_tokens=128,
                    chat_template_kwargs={"enable_thinking": False},
                ),
            )
            (d / "chat.json").write_text(r.text)
        if mode == "check":
            return
        panel = [(c, 512) for c in (1, 2, 4, 8, 16, 32)] + [
            (1, 8192),
            (4, 8192),
            (1, 32768),
        ]
        if mode == "screen":
            panel = [(1, 512), (4, 512)]
        if mode == "resume":
            panel = panel[-2:]
        if mode == "tune":
            panel = [(1, 512), (8, 512), (32, 512), (1, 8192)]
        if mode == "prefill":
            panel = [(1, 512), (8, 512), (1, 8192)]
        if mode == "short":
            panel = [(4, 512), (8, 512), (16, 512), (32, 512)]
        for c, m in panel:
            await wave(c, m, 24, -1)
            for rep in range(2 if mode == "screen" else 3):
                await wave(c, m, 128, rep)


asyncio.run(run())

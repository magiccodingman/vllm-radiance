"""One shared long workspace with independent client branches, never count as independent cold prefill."""

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

import long_agents as lab
import warm_agents as wa

out = Path(sys.argv[1])


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=9500,
        trust_env=False,
    ) as client:

        async def wave(ps, n, tag):
            c = len(ps)
            t = time.monotonic()
            replies = await lab.wave(client, ps, n, tag)
            sec = time.monotonic() - t
            rr = [
                json.loads((out / f"{c}-{tag}.{i}.json").read_text()) for i in range(c)
            ]
            assert all(len(r["tokens"]) == n and r["finish"] == "length" for r in rr)
            cached = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rr]
            ttft = sorted(r["arrivals"][0] for r in rr)
            row = {
                "c": c,
                "label": tag,
                "elapsed": sec,
                "tps": c * n / sec,
                "prompt": sum(map(len, ps)),
                "hits": sum(cached),
                "minimum": min(cached),
                "ttft": statistics.median(ttft),
                "ttft95": ttft[int(c * 0.95)],
                "gen": n,
            }
            with (out / "score.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
            return replies

        p = lab.history(32, 0, 259328)
        y = await wave([p], 32, "seed")
        inputs = [wa.extend(p, y[0], i, 0, 591) for i in range(32)]
        for c in [8, 16, 32]:
            ys = await wave(inputs[:c], 32, "prime")
            inputs[:c] = [
                wa.extend(q, r, i, c, 157) for i, (q, r) in enumerate(zip(inputs, ys))
            ]
            ys = await wave(inputs[:c], 156, "resume")
            inputs[:c] = [
                wa.extend(q, r, i, c + 1, 108)
                for i, (q, r) in enumerate(zip(inputs, ys))
            ]


asyncio.run(main())

"""Long shared project and short independent prompts. Requires private lab."""

import asyncio
import json
import os
import statistics
import sys
import time

import httpx

import long_agents as lab
import warm_agents as wa


async def main():
    out = lab.out
    n = int(sys.argv[2])
    lab.topics *= 8
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=3600,
        trust_env=False,
        limits=httpx.Limits(max_connections=160, max_keepalive_connections=140),
    ) as client:

        async def run(tag, ps, count):
            c = len(ps)
            start = time.monotonic()
            ys = await lab.wave(client, ps, count, tag)
            dt = time.monotonic() - start
            path = out / f"{c}-{tag}"
            rows = [
                json.loads(path.with_suffix(f".{i}.json").read_text()) for i in range(c)
            ]
            assert all(
                len(r["tokens"]) == count
                and r["finish"] == "length"
                and r["usage"]["prompt_tokens"] == len(p)
                for p, r in zip(ps, rows)
            )
            t = sorted(r["arrivals"][0] for r in rows)
            hits = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rows]
            m = [
                json.loads(l)[1]
                for l in path.with_suffix(".metrics").read_text().splitlines()
            ]
            rec = dict(
                c=c,
                tag=tag,
                gen=count,
                elapsed=dt,
                tps=c * count / dt,
                per=count / dt,
                median_user=statistics.median(count / r["seconds"] for r in rows),
                ttft=statistics.median(t),
                p95=t[int(c * 0.95)],
                hit=sum(hits),
                prompt=sum(map(len, ps)),
                peak=max(v["vllm:num_requests_running"] for v in m),
                preempt=m[-1]["vllm:num_preemptions_total"]
                - m[0]["vllm:num_preemptions_total"],
            )
            with (out / "scores.jsonl").open("a") as f:
                print(json.dumps(rec), file=f)
            print(rec, flush=True)
            return ys

        if sys.argv[3:] == ["boundary"]:
            ps = [lab.history(n, i, 4352 + i) for i in range(n)]
            ys = await run("seed", ps, 32)
            for c in (16, 32, 64, 128):
                if c <= n:
                    await run(
                        "revisit",
                        [
                            wa.extend(p, y, i, c, 157)
                            for i, (p, y) in enumerate(zip(ps[:c], ys[:c]))
                        ],
                        156,
                    )
            return
        common = lab.history(32, 0, 258048)
        await run("seed", [common], 32)
        for c in [i for i in (16, 32, 64, 128) if i <= n]:
            ps = [wa.extend(common, [], i, 256 + c, 157) for i in range(c)]
            await run("shared", ps, 156)
        ps = [lab.history(n, i, 4096 - 64 - i * 11) for i in range(n)]
        ys = await run("cold", ps, 32)
        await run(
            "returns",
            [wa.extend(p, y, i, 0, 591) for i, (p, y) in enumerate(zip(ps, ys))],
            156,
        )


if __name__ == "__main__":
    asyncio.run(main())

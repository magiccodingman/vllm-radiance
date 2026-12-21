"""Synchronized agent workload. Collect server-observed concurrency and streaming latency."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

clock = time.perf_counter
prefix = json.loads((Path(__file__).parent / "prefix.json").read_text())


def percentile(a, p):
    return sorted(a)[round((len(a) - 1) * p)] if a else None


async def run():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18746", timeout=180) as c:
        tests = json.loads((Path(__file__).parent / "sanity.json").read_text())
        res = await c.post(
            "/v1/completions",
            json=dict(
                model="muse15",
                prompt=[t["prompt"] for t in tests],
                temperature=0,
                max_tokens=10,
                return_token_ids=True,
            ),
        )
        res.raise_for_status()
        ids = [
            e["token_ids"]
            for e in sorted(res.json()["choices"], key=lambda a: a["index"])
        ]
        assert len(ids) == len(tests)
        (Path(sys.argv[1]) / "sanity-results.json").write_text(json.dumps(ids))

        async def one(idx, context, n):
            prompt = (prefix * ((context + 205) // 206))[:context]
            if idx:
                prompt[150] = 300 + idx
            body = dict(
                model="muse15",
                prompt=prompt,
                temperature=0,
                max_tokens=n,
                ignore_eos=True,
                stream=True,
                stream_options={"include_usage": True},
                return_token_ids=True,
            )
            if (Path(sys.argv[1]) / "config.yaml").exists():
                body.pop("return_token_ids")
            start = clock()
            token_times = []
            count = None
            async with c.stream("POST", "/v1/completions", json=body) as response:
                if response.status_code != 200:
                    raise RuntimeError((await response.aread())[:300])
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or "[DONE]" in line:
                        continue
                    obj = json.loads(line[5:])
                    if obj.get("usage"):
                        count = obj["usage"]["completion_tokens"]
                    for choice in obj.get("choices", []):
                        if choice.get("token_ids") or choice.get("text"):
                            token_times.append(clock() - start)
            if count != n or not token_times:
                raise ValueError("missing timestamps or usage")
            elapsed = clock() - start
            return dict(
                tokens=count,
                ttft=token_times[0],
                duration=elapsed,
                chunks=len(token_times),
                tps=count / elapsed,
                decode_tps=(count - 1) / (token_times[-1] - token_times[0])
                if len(token_times) > 1
                else None,
                p95_chunk_gap=percentile(
                    [b - a for a, b in zip(token_times, token_times[1:])], 0.95
                ),
            )

        async def wave(size, context, n):
            tasks = [asyncio.create_task(one(i, context, n)) for i in range(size)]
            start = clock()
            seen = []

            async def watch():
                while True:
                    resp = await c.get("/metrics")
                    seen.extend(
                        float(line.split()[-1])
                        for line in resp.text.splitlines()
                        if line.startswith("vllm:num_requests_running{")
                    )
                    await asyncio.sleep(0.15)

            observer = asyncio.create_task(watch())
            try:
                rows = await asyncio.gather(*tasks)
                elapsed = clock() - start
            finally:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
            print(
                json.dumps(
                    dict(
                        size=size,
                        context=context,
                        count=n,
                        elapsed=elapsed,
                        peak=max(seen, default=None),
                        tps=sum(r["tokens"] for r in rows) / elapsed,
                        ttft95=percentile([r["ttft"] for r in rows], 0.95),
                        median_request_tps=statistics.median(r["tps"] for r in rows),
                        rows=rows,
                    )
                ),
                flush=True,
            )

        for row in json.loads((Path(__file__).parent / "waves.json").read_text()):
            await wave(*row)


if __name__ == "__main__":
    asyncio.run(run())

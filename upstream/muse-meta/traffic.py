"""Synchronized agent workload. Collect server-observed concurrency and streaming latency."""

import asyncio
import itertools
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
            json={
                "model": "muse15",
                "prompt": [t["prompt"] for t in tests],
                "temperature": 0,
                "max_tokens": 10,
                "return_token_ids": True,
            },
        )
        res.raise_for_status()
        ids = [
            e["token_ids"]
            for e in sorted(res.json()["choices"], key=lambda a: a["index"])
        ]
        assert len(ids) == len(tests)
        (Path(sys.argv[1]) / "sanity-results.json").write_text(json.dumps(ids))

        out = Path(sys.argv[1])
        mode = (out / "tasks").read_text().strip() if (out / "tasks").exists() else ""
        ports = [18746, 18747] if mode == "pair" else [18746]
        extra = mode in ("pair", "chat")
        chat = []
        for port in ports if extra else []:
            for effort, limit in (
                [("none", 64)] if mode == "pair" else [("none", 64), ("low", 512)]
            ):
                answer = await c.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={
                        "model": "muse15",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Calculate 6 times 7. Reply with only the number.",
                            }
                        ],
                        "temperature": 0,
                        "max_tokens": limit,
                        "reasoning_effort": effort,
                    },
                )
                chat.append(
                    [
                        answer.status_code,
                        effort,
                        limit,
                        answer.json()["choices"][0]["finish_reason"]
                        if answer.is_success
                        else None,
                        answer.json()["usage"]["completion_tokens"]
                        if answer.is_success
                        else None,
                        answer.json()["choices"][0]["message"].get("content")
                        if answer.is_success
                        else "unsupported",
                    ]
                )
        if extra:
            (out / "chat.json").write_text(json.dumps(chat))

        async def counts():
            if not extra:
                return [0, 0]
            replies = await asyncio.gather(
                *(c.get(f"http://127.0.0.1:{port}/metrics") for port in ports)
            )
            return [
                sum(
                    float(line.split()[-1])
                    for msg in replies
                    for line in msg.text.splitlines()
                    if line.startswith("radiance:draft_" + key + "_total{")
                )
                for key in ("accepted", "tokens")
            ]

        async def one(idx, context, n, tag):
            prompt = (prefix * ((context + 205) // 206))[:context]
            if tag is not None:
                prompt[10] = tag
            if idx:
                prompt[150] = 300 + idx
            body = {
                "model": "muse15",
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": n,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
                "return_token_ids": True,
            }
            if extra or (out / "config.yaml").exists():
                body.pop("return_token_ids")
            start = clock()
            token_times = []
            count = None
            async with c.stream(
                "POST",
                f"http://127.0.0.1:{ports[idx % len(ports)]}/v1/completions",
                json=body,
            ) as response:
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
            return {
                "tokens": count,
                "ttft": token_times[0],
                "duration": elapsed,
                "chunks": len(token_times),
                "tps": count / elapsed,
                "decode_tps": (count - 1) / (token_times[-1] - token_times[0])
                if len(token_times) > 1
                else None,
                "p95_chunk_gap": percentile(
                    [b - a for a, b in itertools.pairwise(token_times)], 0.95
                ),
            }

        async def wave(size, context, n, tag=None):
            before = await counts()
            tasks = [asyncio.create_task(one(i, context, n, tag)) for i in range(size)]
            start = clock()
            seen = []

            async def watch():
                while True:
                    responses = await asyncio.gather(
                        *(c.get(f"http://127.0.0.1:{port}/metrics") for port in ports)
                    )
                    counts = [
                        sum(
                            float(line.split()[-1])
                            for line in resp.text.splitlines()
                            if line.startswith("vllm:num_requests_running{")
                        )
                        for resp in responses
                    ]
                    seen.append(sum(counts))
                    await asyncio.sleep(0.15)

            observer = asyncio.create_task(watch())
            try:
                rows = await asyncio.gather(*tasks)
                elapsed = clock() - start
            finally:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
            accepted, drafted = [int(y - x) for x, y in zip(before, await counts())]
            print(
                json.dumps(
                    {
                        "size": size,
                        "context": context,
                        "count": n,
                        "elapsed": elapsed,
                        "wave_start": start,
                        "tag": tag,
                        "accepted": accepted if extra else None,
                        "drafted": drafted if extra else None,
                        "peak": max(seen, default=None),
                        "tps": sum(r["tokens"] for r in rows) / elapsed,
                        "ttft95": percentile([r["ttft"] for r in rows], 0.95),
                        "median_request_tps": statistics.median(r["tps"] for r in rows),
                        "rows": rows,
                    }
                ),
                flush=True,
            )

        if mode == "pair":
            await wave(2, 171, 32)
        waves = out / "custom.json"
        if not waves.exists():
            waves = Path(__file__).parent / "waves.json"
        for row in json.loads(waves.read_text()):
            await wave(*row)


if __name__ == "__main__":
    asyncio.run(run())

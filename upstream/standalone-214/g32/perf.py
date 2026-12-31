"""Matched C1-C32 fixed output traffic and same-mode greedy parity, one isolated endpoint."""

import asyncio
import sys

from ladder import Path, enc, httpx, json, os, time

tasks = [
    "Build a Python tool to parse a CSV shipment manifest and report duplicates. Include tests.",
    "Design an inventory reconciliation job and write the full PostgreSQL schema and rollback scripts.",
    "Write a handover for a complex shipping delay with a timeline, mitigation and customer impact.",
    "Write a detailed plan for a Rust command line parser with examples and implementation.",
    "Compare polling and webhooks for tracking an order. Include a comparison table and TypeScript code.",
    "Implement an idempotent Python queue worker with backoff and a dead letter queue. Include tests.",
    "Explain how caches handle invalidation and how to verify consistency with integration tests.",
    "Produce a complete JSON inventory for twenty items with SKU, price, count and warehouse.",
]


async def main(tag):
    async with httpx.AsyncClient(
        timeout=600,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as c:

        async def submit(i, n, trial):
            p = enc(
                f"<|start|>user<|message|>Project {trial}-{i}. "
                + tasks[i % 8]
                + "<|eot|><|start|>assistant to=user<|message|>"
            )
            res = await c.post(
                "http://127.0.0.1:19883/v1/completions",
                json={
                    "model": "muse15",
                    "prompt": p,
                    "max_tokens": n,
                    "temperature": 0,
                    "ignore_eos": True,
                    "return_token_ids": True,
                },
            )
            res.raise_for_status()
            data = res.json()
            ids = data["choices"][0]["token_ids"]
            assert len(ids) == n
            return {"ids": ids, "stats": data["timings"]}

        await submit(1, 48, "warm")
        with Path(f"data/{tag}-perf.jsonl").open("x") as f:
            for trial in (0, 1):
                for n in [1, 4, 8, 16, 32] if not trial else [32, 16, 8, 4, 1]:
                    start = time.monotonic()
                    results = await asyncio.gather(
                        *(submit(i, 192, trial) for i in range(n))
                    )
                    wall = time.monotonic() - start
                    print(n, trial, round(n * 192 / wall, 1), flush=True)
                    print(
                        json.dumps(
                            {"c": n, "trial": trial, "results": results, "wall": wall}
                        ),
                        file=f,
                        flush=True,
                    )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))

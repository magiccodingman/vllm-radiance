"""Compare one standalone TP1 engine and a round-robin pair on identical jobs."""
import asyncio
import json
from pathlib import Path
import sys
import time

import httpx

sys.path.insert(0, str(Path("upstream/iqr-preview").resolve()))
from api_probe import CODE, completion
from mix import JOBS
from workload import describe


async def main():
    async with (
        httpx.AsyncClient(base_url="http://127.0.0.1:18746", timeout=180, trust_env=False) as a,
        httpx.AsyncClient(base_url="http://127.0.0.1:18747", timeout=180, trust_env=False) as b,
    ):
        async def wave(label, clients, texts, limit):
            jobs = [completion(clients[i % len(clients)], text, limit, True, "qwen4-dev")
                    for i, text in enumerate(texts)]
            start = time.perf_counter()
            rows = await asyncio.gather(*jobs)
            wall = time.perf_counter() - start
            print(json.dumps(dict(
                name=label, submitted=len(rows), wall=wall, rows=rows,
                wall_tps=sum(r["tokens"] for r in rows) / wall,
                ttft=describe([r["first_content"] for r in rows]),
            )), flush=True)

        await wave("warm", [a, b], [CODE, CODE], 48)
        for index, client in enumerate((a, b)):
            await wave(f"solo-{index}", [client], [CODE], 768)
        for count in (8, 16, 24):
            await wave(f"one-{count}", [a], JOBS[:count], 256)
            for repeat in range(2):
                await wave(f"both-{count}-{repeat}", [a, b], JOBS[:count], 256)


if __name__ == "__main__":
    asyncio.run(main())

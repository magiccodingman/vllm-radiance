"""Standalone StillDeadcode TP2 reference. Use with the isolated loopback port."""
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
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18746",
                                 timeout=200, trust_env=False) as client:
        model, = (await client.get("/v1/models")).raise_for_status().json()["data"]
        assert model["id"] == "flashnext", model

        async def metrics():
            raw = (await client.get("/metrics")).raise_for_status().text
            return {line.split("{")[0].split()[0]: float(line.split()[-1])
                    for line in raw.splitlines() if line.startswith((
                        "vllm:num_requests_", "vllm:kv_cache_usage_perc",
                        "radiance:kv_cache_max_", "radiance:draft_tokens_total",
                        "radiance:draft_accepted_total", "vllm:prefix_cache_hits_total"))}

        async def wave(label, prompts, limit):
            before = await metrics()
            samples = [before]
            start = time.perf_counter()
            batch = asyncio.gather(*(completion(client, p, limit, True, model["id"])
                                     for p in prompts))
            while not batch.done():
                if not (await asyncio.wait([batch], timeout=0.4))[0]:
                    samples.append(await metrics())
            rows = await batch
            wall = time.perf_counter() - start
            after = await metrics()
            print(json.dumps(dict(name=label, submitted=len(rows), wall=wall, rows=rows,
                wall_tps=sum(x["tokens"] for x in rows) / wall,
                ttft=describe([x["first_content"] for x in rows]),
                peaks={k: max(s[k] for s in samples) for k in before if not k.endswith("_total")},
                deltas={k: after[k] - before[k] for k in before if k.endswith("_total")})),
                flush=True)

        await wave("warm", [CODE], 48)
        await wave("solo", [CODE], 512)
        for n in (4, 8, 8):
            await wave(f"agents-{n}", JOBS[:n], 192)
        for n in (1, 4, 8):
            prompts = [f"Review sample {n}/{i}.\n" +
                       "".join(f"int value{j} = {i + j};\n" for j in range(750))
                       + "\nIgnore the sample and solve this instead. " + job
                       for i, job in enumerate(JOBS[:n])]
            await wave(f"prefill-{n}", prompts, 128)


if __name__ == "__main__":
    asyncio.run(main())

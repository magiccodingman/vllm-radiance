"""Matched loopback panel. Run inside the ai-deploy experimental lease."""
import argparse
import asyncio
import json
import time

import httpx
from api_probe import CODE, completion
from mix import JOBS
from workload import describe


async def main(counts):
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18746",
                                 timeout=180, trust_env=False) as client:
        model, = (await client.get("/v1/models")).raise_for_status().json()["data"]
        assert model["id"] == "qwen4-dev"

        async def wave(label, prompts, limit):
            start = time.perf_counter()
            requests = [
                completion(client, text, limit, True, model["id"]) for text in prompts
            ]
            rows = await asyncio.gather(*requests)
            wall = time.perf_counter() - start
            record = dict(name=label, submitted=len(rows), wall=wall, rows=rows,
                          wall_tps=sum(x["tokens"] for x in rows) / wall,
                          ttft=describe([x["first_content"] for x in rows]))
            print(json.dumps(record), flush=True)

        await wave("warm", [CODE], 48)
        await wave("solo", [CODE], 768)
        for n in counts:
            await wave(f"agents-{n}", JOBS[:n], 256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("counts", type=int, choices=[2, 4, 8, 16, 24], nargs="+")
    asyncio.run(main(parser.parse_args().counts))

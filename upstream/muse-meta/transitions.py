"""Keep one greedy stream live while peers join and drain. Record token evidence only."""
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx


async def run(out):
    prefix = json.loads(Path(__file__).with_name("prefix.json").read_text())
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18746", timeout=120) as client:
        async def submit(i, n):
            prompt = prefix.copy()
            if i:
                prompt[150] = 300 + i
            start = time.monotonic()
            response = await client.post("/v1/completions", json=dict(
                model="muse15", prompt=prompt, temperature=0, max_tokens=n,
                ignore_eos=True, return_token_ids=True))
            response.raise_for_status()
            ids = response.json()["choices"][0]["token_ids"]
            if len(ids) != n:
                raise ValueError("unfinished stream")
            return dict(row=i, start=start, elapsed=time.monotonic()-start, tokens=n,
                        hashes=[hashlib.sha256(json.dumps(ids[j:j+32]).encode()).hexdigest()
                                for j in range(0, n, 32)])

        with (out / "transitions.jsonl").open("x") as f:
            for peers in (0, 7, 31, 0):
                start = time.monotonic()
                jobs = [asyncio.create_task(submit(0, 768))]
                if peers:
                    await asyncio.sleep(.4)
                    jobs.extend(asyncio.create_task(submit(i, 128 if i <= 3 else 64))
                                for i in range(1, peers+1))
                rows = await asyncio.gather(*jobs)
                print(json.dumps(dict(peers=peers, elapsed=time.monotonic()-start,
                                      rows=rows)), file=f, flush=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))

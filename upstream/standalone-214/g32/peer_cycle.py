import asyncio
import json
import os
import time

import httpx

import long_agents as lab


async def go():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=360,
        trust_env=False,
    ) as c:

        async def peer():
            await asyncio.sleep(3)
            t = time.monotonic()
            r = await c.post(
                "/v1/chat/completions",
                json=dict(
                    model="trial535",
                    messages=[dict(role="user", content="Name two cities.")],
                    max_tokens=48,
                    temperature=0,
                ),
            )
            print("peer", r.status_code, time.monotonic() - t, flush=True)
            r.raise_for_status()
            (lab.out / "peer.json").write_text(json.dumps(r.json()))

        lab.topics *= 8
        ps = [lab.history(4, i, 61 * 1024 - 64 - 811 * i) for i in range(4)]
        await lab.wave(c, ps, 32, "prime")
        print("started", time.monotonic(), flush=True)
        await asyncio.gather(peer(), lab.wave(c, ps, 1536, "cycle"))


asyncio.run(go())

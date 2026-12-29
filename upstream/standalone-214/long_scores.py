"""Reproduce the first long cross-build flip with a fixed branch and scores."""
import asyncio
import hashlib
import json
import os

import httpx

from continuations import validate_scores
from long_agents import branch, history


async def main():
    prompt = branch([history(16, 7)] * 8)[7]
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=600,
        trust_env=False,
    ) as client:
        r = await client.post(
            "/v1/completions",
            json=dict(
                model="muse15",
                prompt=prompt,
                max_tokens=16,
                temperature=0,
                ignore_eos=True,
                return_token_ids=True,
                logprobs=5,
            ),
        )
        r.raise_for_status()
        ch = r.json()["choices"][0]
        top = [
            [[z["id"], z["logprob"]] for z in a["top_logprobs"]]
            for a in ch["logprobs"]["content"]
        ]
        validate_scores([dict(top=top)])
        ids = ch["token_ids"]
        if len(ids) != 16 or len(top) != 16 or any(
            len(t) != 5 or t[0][0] != token for token, t in zip(ids, top)
        ):
            raise ValueError("inconsistent long score trace")
        print(json.dumps(dict(
            prompt=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
            ids=ids, top=top,
        )))


if __name__ == "__main__":
    asyncio.run(main())

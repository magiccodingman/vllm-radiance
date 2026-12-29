"""Countercheck short-budget speed with nonempty, automatically gradable responses."""

import asyncio
import json
import os
import time

import httpx

CASES = [
    ("Return only the city in this address: 23 High St, Bristol, UK.", "Bristol"),
    (
        "Only the result, no units. A box contains 17 pairs of socks. How many socks?",
        "34",
    ),
    ("Print only stdout for this Python: print(sum(range(7)))", "21"),
    (
        "Reply with just the order id for pears. id FR-204 apples, id FR-108 pears.",
        "FR-108",
    ),
    ("What is the chemical symbol of tin? Reply with just the symbol.", "Sn"),
    ("Print only the third item in the list: blue, red, green, teal.", "green"),
    ("Answer just YES or NO. Can 2024-02-29 be a valid ISO calendar date?", "YES"),
    ("Return the uppercase form of the word avocado. Nothing else.", "AVOCADO"),
]


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        trust_env=False,
        timeout=120,
    ) as client:

        async def ask(index, wave):
            prompt, expected = CASES[index]
            start = time.monotonic()
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "muse15",
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": 1024,
                    "messages": [
                        {"role": "user", "content": f"Task {wave}-{index}. " + prompt}
                    ],
                },
            )
            elapsed = time.monotonic() - start
            r.raise_for_status()
            d = r.json()
            c = d["choices"][0]
            answer = (c["message"].get("content") or "").strip()
            return dict(
                index=index,
                seconds=elapsed,
                generated=d["usage"]["completion_tokens"],
                finish=c["finish_reason"],
                visible=bool(answer),
                exact=answer == expected,
                answer=answer[:60],
            )

        await ask(0, 0)
        for width in [1, 8]:
            for i in range(0, len(CASES), width):
                t = time.monotonic()
                results = await asyncio.gather(
                    *(ask(j, width) for j in range(i, i + width))
                )
                print(
                    json.dumps(
                        dict(width=width, wall=time.monotonic() - t, answers=results)
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    asyncio.run(main())

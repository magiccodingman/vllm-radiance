"""Additional untuned validation of money arithmetic and exact JSON generation."""

import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx


async def main(tag, explicit=False):
    path = Path("quality/heldout.jsonl")
    expected = json.loads(Path("quality/quality_manifest.json").read_text())["splits"][
        "validation"
    ]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    prompts = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        src = row["source"]
        if src.split(".")[0] not in ("math", "tools"):
            continue
        q, a = (
            row["prompt"]
            .removeprefix("<|start|>user<|message|>")
            .split("<|eot|><|start|>assistant to=user<|message|>")
        )
        if explicit:
            if not src.startswith("tools."):
                continue
            q += ' Use exactly the top-level keys "name" (function name) and "arguments" (object).'
        prompts.append((src, q, a))
    assert len(prompts) == (20 if explicit else 40)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=240,
        trust_env=False,
    ) as client:

        async def one(sample):
            src, q, a = sample
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "muse15",
                    "messages": [{"role": "user", "content": q}],
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": 1024,
                },
            )
            r.raise_for_status()
            z = r.json()
            reply = z["choices"][0]
            text = reply["message"]["content"] or ""
            if src.startswith("tools"):
                try:
                    obj = json.loads(text)
                    ok = (
                        obj == json.loads(a)
                        and type(obj["arguments"]["min_units"]) is int
                    )
                except (ValueError, KeyError, TypeError):
                    ok = False
            else:
                from decimal import Decimal, InvalidOperation

                nums = re.findall(
                    r"(?<![\d.])[-−+]?\s*\$?\s*[-−+]?\s*\d+(?:\.\d+)?",
                    text.replace(",", ""),
                )
                try:
                    ok = bool(nums) and Decimal(
                        re.sub(r"[\s$]", "", nums[-1]).replace("−", "-")
                    ) == Decimal(a.split("$")[-1].rstrip("."))
                except InvalidOperation:
                    ok = False
            return {
                "id": src,
                "pass": ok and reply["finish_reason"] == "stop",
                "finish": reply["finish_reason"],
                "content": text,
                "tokens": z["usage"]["completion_tokens"],
            }

        with open("extra/" + tag + "-gen.jsonl", "x") as f:  # noqa: ASYNC230 - local, between waves
            for n in (20,) if explicit else (8, 32):
                start = time.monotonic()
                batch = (
                    prompts if explicit else (prompts[:8] if n == 8 else prompts[8:])
                )
                results = await asyncio.gather(*(one(x) for x in batch))
                elapsed = time.monotonic() - start
                for row in results:
                    print(json.dumps(dict(row, c=n, wall=elapsed)), file=f, flush=True)
                print(n, sum(x["pass"] for x in results), elapsed, flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2:] == ["--explicit"]))

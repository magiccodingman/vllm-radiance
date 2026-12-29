"""Authenticated local probe for short prefills crossing the 64-row boundary."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

from continuations import validate_scores

LENGTHS = (9, 16, 31, 32, 47, 63, 64, 65, 66, 127, 128, 129, 171, 193, 257, 385)


async def run(lengths=LENGTHS):
    order_ids = list(range(len(lengths)))
    import httpx
    from tokenizers import Tokenizer

    root = Path(os.environ["RAD_TOKENIZER_ROOT"])
    tok = Tokenizer.from_file(
        str(root / "Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json")
    )
    prompts = [
        tok.encode(
            f"Item {i}: start a detailed review. " + " Costs and timelines." * n,
            add_special_tokens=False,
        ).ids[:n]
        for i, n in enumerate(lengths)
    ]
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        trust_env=False,
        timeout=180,
    ) as h:

        async def call(i):
            r = await h.post(
                "/v1/completions",
                json=dict(
                    model="muse15",
                    prompt=prompts[i],
                    max_tokens=16,
                    temperature=0,
                    ignore_eos=True,
                    return_token_ids=True,
                    logprobs=5,
                ),
            )
            r.raise_for_status()
            ch = r.json()["choices"][0]
            ids = ch["token_ids"]
            top = [
                [[z["id"], z["logprob"]] for z in a["top_logprobs"]]
                for a in ch["logprobs"]["content"]
            ]
            validate_scores([dict(top=top)])
            if (
                len(ids) != 16
                or len(top) != 16
                or any(len(t) != 5 or t[0][0] != token for token, t in zip(ids, top))
            ):
                raise ValueError("incomplete or inconsistent result")
            return dict(
                i=i,
                length=len(prompts[i]),
                ids=ids,
                top=top,
                prompt=hashlib.sha256(json.dumps(prompts[i]).encode()).hexdigest(),
            )

        for order in [[i] for i in order_ids] + [
            order_ids,
            order_ids[::-1],
            order_ids[::2] + order_ids[1::2],
        ]:
            print(
                json.dumps(await asyncio.gather(*(call(i) for i in order))), flush=True
            )


def compare(paths, lengths=LENGTHS):
    order_ids = list(range(len(lengths)))
    seen = {}
    failures = []
    for path in paths:
        waves = list(map(json.loads, path.read_text().splitlines()))
        orders = [[i] for i in order_ids] + [order_ids, order_ids[::-1], order_ids[::2] + order_ids[1::2]]
        for n, (wave, order) in enumerate(zip(waves, orders, strict=True)):
            if [r["i"] for r in wave] != order:
                raise ValueError("request order")
            for row in wave:
                validate_scores([row])
                if len(row["ids"]) != 16 or len(row["top"]) != 16 or any(
                    len(t) != 5 or t[0][0] != token
                    for token, t in zip(row["ids"], row["top"], strict=True)
                ):
                    raise ValueError("incomplete boundary capture")
                i = row["i"]
                ref = seen.setdefault(i, row)
                if row["length"] != lengths[i] or row["prompt"] != ref["prompt"]:
                    raise ValueError("unmatched history")
                if ref != row:
                    failures.append([str(path), n, i, row["ids"] == ref["ids"]])
    return failures


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        asyncio.run(run())
    else:
        failed = compare(list(map(Path, sys.argv[1:])))
        print(json.dumps(dict(failures=failed)))
        raise SystemExit(bool(failed))

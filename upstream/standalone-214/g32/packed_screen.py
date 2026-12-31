"""From lab root with ladder.py on PYTHONPATH. Emit one cold and five warm 65K checks."""

import hashlib
import json
import os
import sys

import httpx
from ladder import enc

tag = sys.argv[1]
with (
    httpx.Client(
        timeout=300,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as c,
    open("extra/" + tag + ".jsonl", "x") as f,
):
    p = enc("<|start|>user<|message|>Audit this log.\n")
    for n in range(4100):
        p += enc(
            f"batch {n}: line {n % 339} arrived in warehouse {n % 13}. Code {n + 72343}.\n"
        )
    for i in range(6):
        inp = p[:65012] + enc(
            f"\nItem {i}. Write code to aggregate quantities and detect outliers with reproducible unit tests.<|eot|><|start|>assistant to=user<|message|>"
        )
        r = c.post(
            "http://127.0.0.1:19883/v1/completions",
            json={
                "model": "muse15",
                "prompt": inp,
                "max_tokens": 192,
                "temperature": 0,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        r.raise_for_status()
        b = r.json()
        ids = b["choices"][0]["token_ids"]
        assert len(ids) == 192
        print(
            json.dumps(
                {
                    "i": i,
                    "digest": hashlib.sha256(str(ids).encode()).hexdigest(),
                    "stats": b["timings"],
                }
            ),
            file=f,
            flush=True,
        )

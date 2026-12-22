"""Compare the frozen focal row at increasing speculative verification widths."""

import json
import sys
from pathlib import Path

import httpx

prefix = json.loads(Path(__file__).with_name("prefix.json").read_text())
samples = []
with httpx.Client(base_url="http://127.0.0.1:18746", timeout=90) as c:
    for size, context, count in [
        (1, 171, 128),
        (4, 171, 128),
        (16, 171, 64),
        (32, 171, 64),
        (1, 8064, 128),
        (1, 8064, 128),
    ]:
        prompts = [(prefix * ((context + 205) // 206))[:context] for _ in range(size)]
        for i in range(1, size):
            prompts[i][150] = 300 + i
        response = c.post(
            "/v1/completions",
            json={
                "model": "muse15",
                "prompt": prompts,
                "temperature": 0,
                "max_tokens": count,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        response.raise_for_status()
        choices = sorted(response.json()["choices"], key=lambda r: r["index"])
        assert [v["index"] for v in choices] == list(range(size))
        assert all(len(v["token_ids"]) == count for v in choices)
        samples.append([v["token_ids"] for v in choices])
Path(sys.argv[1], "panel.json").write_text(json.dumps(samples))

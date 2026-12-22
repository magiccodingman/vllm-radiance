"""Small greedy agent mix. Preserve token hashes and drafter counters per request batch."""

import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

CASES = [
    "In C# write a thread safe bounded LRU cache with invalidation. Include code and tests.",
    "Explain why a request can time out after its transaction committed. Design a retry policy.",
    "Return JSON only. Generate ten example tool calls for reading files, each with name and arguments.",
    "Review this patch and suggest alternatives. - await stream.FlushAsync(); + stream.FlushAsync().Wait();",
    "Repeat this C# exactly without markdown.\n"
    + "".join(f"public int Field{i} {{ get; init; }}\n" for i in range(36)),
]


def counters(client):
    lines = client.get("/metrics").text.splitlines()
    return {
        line.split("{")[0]
        + (
            "@" + line.split('position="')[1].split('"')[0]
            if 'position="' in line
            else ""
        ): float(line.split()[-1])
        for line in lines
        if line.startswith("radiance:draft_") and "_total{" in line
    }


def run(out):
    sampled = (out / "sampled").exists()
    with (
        httpx.Client(base_url="http://127.0.0.1:18746", timeout=60) as client,
        (out / "mix.jsonl").open("w") as f,
    ):
        for i in range(len(CASES) + 1):
            prompts = [CASES[i]] if i < len(CASES) else CASES
            before = counters(client)
            start = time.monotonic()
            response = client.post(
                "/v1/completions",
                json=dict(
                    model="muse15",
                    prompt=prompts,
                    temperature=0.7 if sampled else 0,
                    **({"seed": 9821} if sampled else {}),
                    max_tokens=192,
                    return_token_ids=True,
                    ignore_eos=True,
                ),
            )
            elapsed = time.monotonic() - start
            response.raise_for_status()
            choices = sorted(response.json()["choices"], key=lambda c: c["index"])
            ids = [x["token_ids"] for x in choices]
            assert len(ids) == len(prompts) and all(len(v) == 192 for v in ids)
            stats = {
                k: v - before.get(k, 0)
                for k, v in counters(client).items()
                if v != before.get(k, 0)
            }
            print(
                json.dumps(
                    {
                        "sampled": sampled,
                        "case": i,
                        "elapsed": elapsed,
                        "tps": 192 * len(ids) / elapsed,
                        "hashes": [
                            hashlib.sha256(json.dumps(v).encode()).hexdigest()
                            for v in ids
                        ],
                        "stats": stats,
                    }
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))

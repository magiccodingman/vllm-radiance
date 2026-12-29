"""Dual Muse long-agent benchmark. Run with the pinned INT4 tokenizer and isolated endpoint."""

import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

clock = time.monotonic
out = Path(sys.argv[1])
tok = Tokenizer.from_file(
    str(
        Path(os.environ["RAD_TOKENIZER_ROOT"])
        / "Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json"
    )
)
topics = [
    (
        "Python",
        "Implement a Python queue consumer with bounded retries, idempotent writes and pytest coverage",
    ),
    (
        "planning",
        "Write a project handover for a warehouse move with phases, dependencies, contingency plans and a detailed owner matrix",
    ),
    (
        "SQL",
        "Write a PostgreSQL migration for an inventory ledger with constraints, indexes, upserts, rollback and integration tests",
    ),
    (
        "review",
        "Review the event processing design for concurrency hazards and propose specific code changes with tests",
    ),
    (
        "operations",
        "Prepare an incident review for a shipping delay with a timeline, competing causes and follow-up actions",
    ),
    (
        "TypeScript",
        "Implement a paginated order viewer in TypeScript with filtering, validation, error states and tests",
    ),
    (
        "research",
        "Compare three demand forecasting methods, their assumptions, experimental design and sources of bias",
    ),
    (
        "documentation",
        "Write the user guide for a parcel tracking API with sample requests, response schemas and troubleshooting",
    ),
    (
        "Rust",
        "Build a Rust crate for processing inventory changes using enums, error handling and tests",
    ),
    (
        "analytics",
        "Plan a dashboard for warehouse throughput with KPI definitions, query examples and data quality alerts",
    ),
    (
        "testing",
        "Develop a detailed test plan for package returns with edge cases, data fixtures and expected results",
    ),
    (
        "support",
        "Prepare a support conversation guide with example dialogues for 12 difficult shipment scenarios",
    ),
    (
        "Go",
        "Implement a Go service with a bounded worker pool, cancellation, metrics and unit tests",
    ),
    (
        "design",
        "Compare event sourcing and relational snapshots for a parcel ledger with worked transaction histories",
    ),
    (
        "data",
        "Write Python code to reconcile two CSV manifests with discrepancies, reporting and test cases",
    ),
    (
        "writing",
        "Draft a detailed training manual for new shift supervisors with examples, checklists and exercises",
    ),
]


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def history(c, i, length=261120):
    rng = random.Random(c * 100 + i)
    name, task = topics[i]
    ids = enc(
        f"<|start|>user<|message|>Project {c}-{i} {task}. Here is our working history.\n"
    )
    j = 0
    while len(ids) < length:
        docs = []
        for _ in range(24):
            j += 1
            depot = rng.choice(
                ["Seattle", "Reno", "Denver", "Boise", "Atlanta", "Boston", "Orlando", "Omaha"]
            )
            item = rng.choice(
                ["cartons", "envelopes", "sleeves", "pallets", "crates", "labels", "scanners"]
            )
            n = rng.randrange(2, 900)
            event = rng.choice(["recount", "transfer", "receipt", "return", "shipment"])
            action = rng.choice(
                [
                    "check duplicate labels",
                    "reconcile the daily totals",
                    "verify the original invoice",
                    "update the manifest",
                    "replay missing events",
                ]
            )
            if name in (
                "Python",
                "Go",
                "SQL",
                "Rust",
                "TypeScript",
                "testing",
                "data",
                "review",
            ):
                rec = f"case {j}: event({depot!r}, {item!r}, {n}, {event!r}); expected={n + 4}, actual={n}. TODO {action}."
            else:
                rec = f"Meeting {j}: {depot} reported a {event} of {n} {item}. Shift {j % 3 + 1} will {action} before the next audit."
            docs.append(rec)
        ids += enc(
            "\n".join(docs)
            + "<|eot|><|start|>assistant to=user<|message|>I logged the "
            + depot
            + " actions. Next I will "
            + action
            + ".<|eot|><|start|>user<|message|>Here are more updates.\n"
        )
    end = enc(
        "\nNow start the deliverable. "
        + task
        + ". Cover at least 12 examples in depth.<|eot|><|start|>assistant"
    )
    return ids[: length - len(end)] + end


def follow(ids, i):
    end = enc(
        "\nContinue the work. "
        + topics[i][1]
        + ". Give the next substantial section in full, including 12 worked examples. Avoid repeating your introduction.<|eot|><|start|>assistant"
    )
    tail = enc(
        "<|eot|><|start|>user<|message|>New note. " + "Include the edge cases. " * 30
    )
    assert 5 < 261632 - len(ids) - len(end) <= len(tail)
    return ids + tail[: 261632 - len(ids) - len(end)] + end


async def wave(client, inputs, n, label, *, stagger=0.0):
    c = len(inputs)
    path = out / f"{c}-{label}"
    payloads = [
        json.dumps(
            dict(
                model="muse15",
                prompt=p,
                max_tokens=n,
                temperature=0,
                ignore_eos=True,
                return_token_ids=True,
                stream=True,
                stream_options={"include_usage": True},
            ),
            separators=(",", ":"),
        ).encode()
        for p in inputs
    ]

    async def one(i):
        if stagger:
            await asyncio.sleep(i * stagger)
        issued = clock() if stagger else t
        stamps = []
        ids = []
        usage = {}
        finish = None
        async with client.stream(
            "POST",
            "/v1/completions",
            content=payloads[i],
            headers={"Content-Type": "application/json"},
        ) as r:
            if r.status_code != 200:
                raise RuntimeError((r.status_code, (await r.aread())[:225]))
            async for line in r.aiter_lines():
                if not line.startswith("data:") or "[DONE]" in line:
                    continue
                data = json.loads(line[5:])
                if "error" in data:
                    raise RuntimeError(str(data["error"])[:200])
                if data.get("usage"):
                    usage = data["usage"]
                for ch in data["choices"]:
                    batch = ch.get("token_ids", [])
                    ids.extend(batch)
                    stamps.extend([clock() - issued] * len(batch))
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        row = dict(
            topic=topics[i][0],
            usage=usage,
            finish=finish,
            seconds=clock() - issued,
            issued_after=issued - t,
            arrivals=stamps,
            input_sha=hashlib.sha256(payloads[i]).hexdigest(),
            tokens=ids,
        )
        path.with_suffix(f".{i}.json").write_text(json.dumps(row))
        print(label, c, i, len(ids), usage, flush=True)
        assert len(ids) == n and usage["prompt_tokens"] == len(inputs[i])
        return row

    async def monitor():
        with path.with_suffix(".metrics").open("w") as f:
            while True:
                r = await client.get("/metrics")
                print(
                    json.dumps(
                        [
                            clock() - t,
                            {
                                s.split("{")[0]: float(s.split()[-1])
                                for s in r.text.splitlines()
                                if 'model_name=' not in s or 'model_name="muse15"' in s
                                if s.startswith(
                                    (
                                        "vllm:num_requests_",
                                        "vllm:kv_cache_usage",
                                        "vllm:num_preemptions",
                                        "radiance:draft_",
                                        "radiance:prefix_cache_",
                                        "vllm:prefix_cache_hits",
                                    )
                                )
                            },
                        ]
                    ),
                    file=f,
                    flush=True,
                )
                await asyncio.sleep(0.5)

    print("start", c, label, clock(), flush=True)
    t = clock()
    watcher = asyncio.create_task(monitor())
    try:
        rows = await asyncio.gather(*(one(i) for i in range(c)))
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    return [r["tokens"] for r in rows]


def branch(inputs):
    # Replay an alternate next task off the exact last 4096-token prefill boundary.
    turns = []
    for i, x in enumerate(inputs):
        tail = enc(
            "\nPrepare a detailed handover for this project. "
            + "Use the history above. Include practical, specific examples and explain the tradeoffs. "
            * 24
        )
        task = enc(
            "\n"
            + topics[i][1]
            + ". Produce a complete deliverable including at least 50 detailed edge cases with worked examples and detailed rationale. Continue until the entire deliverable is complete.<|eot|><|start|>assistant"
        )
        assert len(task) < 256 <= len(tail)
        turns.append(x[:258048] + tail[: 256 - len(task)] + task)
    return turns


async def main():
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=3800,
        trust_env=False,
    ) as client:
        if sys.argv[2:] == ["--ladder"]:
            # Grow the same thread, then repeat each exact input warm.
            for k in (8, 32, 64, 128, 256, 512, 1024):
                length = k * 1024 - 512
                inputs = [history(1, 0, length)]
                start = await wave(client, inputs, 128, f"k{k}start")
                replay = await wave(client, inputs, 128, f"k{k}repeat")
                if start != replay:
                    raise ValueError(f"greedy replay changed at {k} Ki tokens")
            return
        if sys.argv[2:]:
            raise ValueError("expected DIRECTORY [--ladder]")
        inputs = [history(16, i) for i in range(16)]
        replies = await wave(client, inputs, 384, "fresh")
        turns = [follow(x + y, i) for i, (x, y) in enumerate(zip(inputs, replies))]
        await wave(client, turns, 512, "resume")
        for c in [16, 8, 4, 2, 1]:
            await wave(client, branch(inputs[:c]), 3840, "sustained")


if __name__ == "__main__":
    asyncio.run(main())

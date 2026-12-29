"""Fixed waves of synthetic Muse chat tasks. Output is exclusive-create JSONL."""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter as clock

import httpx

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_bin",
            "description": "Return the current warehouse bin code for a ticket.",
            "parameters": {
                "type": "object",
                "properties": {"ticket": {"type": "string"}},
                "required": ["ticket"],
            },
        },
    }
]
JOBS = ("greater than", "less than or equal to", "equal to", "not equal to")


def lookup_bin(ticket):
    return "BIN-" + hashlib.sha256(ticket.encode()).hexdigest()[:8].upper()


def prompt(kind, i):
    ticket = f"WH-{32145 + 73 * i}"
    if kind == "agent":
        return f"Call lookup_bin exactly once for ticket {ticket}. Then reply with only the exact bin code, without quotes."
    return (
        f"Task {ticket}. Write only this C# method with its body, no class, prose or markdown. "
        "public static int Count(int[] values, int target) "
        f"Return the number of array elements {JOBS[i % 4]} target. "
        "Count duplicates. The array is non-null and may be empty. Do not modify it."
    )


async def task(client, kind, i):
    row = {"kind": kind, "i": i, "turns": [], "valid": False}
    messages = [{"role": "user", "content": prompt(kind, i)}]

    async def ask():
        body = {
            "model": "muse15",
            "messages": messages,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_tokens": 512 if kind == "agent" else 1024,
        }
        if kind == "agent":
            body.update(tools=TOOLS, tool_choice="auto")
        start = clock()
        response = await client.post("/v1/chat/completions", json=body)
        turn = {"status": response.status_code, "seconds": clock() - start}
        row["turns"].append(turn)
        response.raise_for_status()
        data = response.json()
        (choice,) = data["choices"]
        turn.update(choice=choice, usage=data["usage"])
        return choice["finish_reason"], choice["message"]

    started = clock()
    try:
        finish, msg = await ask()
        if kind == "agent":
            (call,) = msg["tool_calls"]
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if not (
                finish == "tool_calls"
                and call["type"] == "function"
                and call["id"]
                and fn["name"] == "lookup_bin"
                and args == {"ticket": f"WH-{32145 + 73 * i}"}
            ):
                raise ValueError("tool")
            row["expected"] = lookup_bin(args["ticket"])
            messages.extend(
                [
                    msg,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": "lookup_bin",
                        "content": json.dumps({"bin": row["expected"]}),
                    },
                ]
            )
            finish, msg = await ask()
        answer = (msg.get("content") or "").strip()
        row["valid"] = bool(
            finish == "stop"
            and not msg.get("tool_calls")
            and answer
            and (kind == "code" or answer == row["expected"])
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
        row["error"] = type(e).__name__
    row["seconds"] = clock() - started
    return row


async def run(args):
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{args.port}",
        timeout=650,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as client:
        with args.out.open("x") as f:
            for kind in args.kind:
                for c in args.concurrency:
                    rows = []
                    wall = 0
                    for offset in range(0, args.tasks or c, c):
                        start = clock()
                        wave = await asyncio.gather(
                            *(task(client, kind, i) for i in range(offset, offset + c))
                        )
                        elapsed = clock() - start
                        wall += elapsed
                        for row in wave:
                            row.update(c=c, wave_s=elapsed, port=args.port)
                            print(json.dumps(row), file=f)
                        f.flush()
                        rows.extend(wave)
                    times = sorted(r["seconds"] for r in rows)
                    tokens = sum(
                        t.get("usage", {}).get("completion_tokens", 0)
                        for r in rows
                        for t in r["turns"]
                    )
                    print(
                        json.dumps(
                            dict(
                                kind=kind,
                                c=c,
                                n=len(rows),
                                seconds=wall,
                                p50_s=times[math.ceil(0.5 * len(rows)) - 1],
                                p95_s=times[math.ceil(0.95 * len(rows)) - 1],
                                output_tokens=tokens,
                                tps=tokens / wall,
                                errors=sum("error" in r for r in rows),
                                **{
                                    (
                                        "passed" if kind == "agent" else "pending_tests"
                                    ): sum(r["valid"] for r in rows)
                                },
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, default=19883)
    p.add_argument(
        "--kind", nargs="+", choices=["agent", "code"], default=["agent", "code"]
    )
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 16, 32])
    p.add_argument(
        "--tasks", type=int, help="tasks per kind per concurrency, default one wave"
    )
    args = p.parse_args()
    if any(
        c < 1 or (args.tasks is not None and (args.tasks < 1 or args.tasks % c))
        for c in args.concurrency
    ):
        p.error("require positive concurrency and complete waves")
    asyncio.run(run(args))

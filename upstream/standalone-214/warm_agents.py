"""Replay synthetic short tool turns against an isolated Muse server. See WARM.md."""

import asyncio
import hashlib
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

import long_agents as lab
import warm_seed

out = lab.out
lab.topics *= 8


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def extend(p, reply, i, turn, size):
    tail = lab.enc(
        f"<|eot|><|start|>user<|message|>Run {turn}, project {i}. Test output: "
        + "The validation found a duplicate manifest. " * (size // 4 + 1)
    )
    end = lab.enc(
        " Continue with concrete fixes and examples. <|eot|><|start|>assistant"
    )
    assert len(end) < size < len(tail)
    return p + reply + tail[: size - len(end)] + end


async def main():
    count, k, turns = map(int, sys.argv[2:5])
    control = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    stagger = float(os.getenv("WARM_STAGGER", "0"))
    if not (
        1 <= count <= (128 if k else 32)
        and turns >= 1
        and stagger >= 0
        and (k == 0 or 4 <= k <= 255)
    ):
        raise ValueError(
            "expected DIRECTORY COUNT KIB TURNS [CONTROL]; KIB=0 selects mixed"
        )
    if (out / "turn0.json").exists() or (
        control and control.resolve() == out.resolve()
    ):
        raise ValueError("use a fresh output directory")

    inputs = (
        []
        if k == 255
        else [
            lab.history(
                count,
                i,
                ([8] * 12 + [32] * 8 + [64] * 6 + [128] * 4 + [252] * 2)[i] * 1024
                if not k
                else k * 1024 - 64 - (811 * i) % 3072,
            )
            for i in range(count)
        ]
    )
    if k == 255:
        if turns != 1:
            raise ValueError("255 Ki stress mode accepts one warm wave")
        inputs = [lab.history(16, i, 261120) for i in range(count)]

    def size(i, turn):
        return (
            591
            if k == 255
            else [591, 317, 1945, 591, 766, 220, 1531, 591][(i + turn) % 8]
        )

    mode = os.getenv("WARM_SEED", "")
    if mode:
        if (
            mode not in ("save", "restore")
            or (mode == "restore") != bool(control)
            or (out / "turn1.json").exists()
            or (out / "seed.json").exists()
        ):
            raise ValueError(
                "save with no control or restore with the seed control into a fresh directory"
            )
        identity = warm_seed.manifest(os.environ["WARM_PIN"], inputs)
        if mode == "restore":
            inputs = warm_seed.resume(control, identity, inputs, extend, size)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883",
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
        timeout=9500,
        trust_env=False,
    ) as client:
        for turn in range(int(mode == "restore"), turns + 1):
            label = f"turn{turn}"
            n = 156 if turn else 32
            assert max(map(len, inputs)) + n <= 262144
            start = time.monotonic()
            replies = await lab.wave(
                client, inputs, n, label, stagger=stagger if turn else 0
            )
            elapsed = time.monotonic() - start
            rows = []
            for i, (p, y) in enumerate(zip(inputs, replies)):
                name = f"{count}-{label}.{i}.json"
                r = json.loads((out / name).read_text())
                u = r["usage"]
                assert (
                    len(y) == n
                    and u["prompt_tokens"] == len(p)
                    and u["completion_tokens"] == n
                    and len(r["arrivals"]) == n
                    and r["finish"] == "length"
                )
                ref = json.loads((control / name).read_text()) if control else r
                if ref["input_sha"] != r["input_sha"]:
                    raise ValueError("input drift")
                cached = u["prompt_tokens_details"]["cached_tokens"]
                a = r["arrivals"]
                rows.append(
                    {
                        "i": i,
                        "prompt": len(p),
                        "cached": cached,
                        "prefill": len(p) - cached,
                        "ttft": a[0],
                        "duration": r["seconds"],
                        "issued_after": r["issued_after"],
                        "input_sha": r["input_sha"],
                        "gap": max(b - a0 for a0, b in itertools.pairwise(a)),
                        "output": digest(y),
                        "match": y == ref["tokens"],
                    }
                )
                inputs[i] = extend(
                    p,
                    ref["tokens"],
                    i,
                    turn,
                    size(i, turn),
                )

            def pct(key, q, rows=rows):
                return sorted(r[key] for r in rows)[
                    max(0, int(q * len(rows) + 0.99999) - 1)
                ]

            stats = {
                "turn": turn,
                "elapsed": elapsed,
                "tps": count * n / elapsed,
                "ttft": statistics.median(r["ttft"] for r in rows),
                "p95": pct("ttft", 0.95),
                "gap95": pct("gap", 0.95),
                "prefill": sum(r["prefill"] for r in rows),
                "matches": sum(r["match"] for r in rows),
            }
            print(stats, flush=True)
            (out / f"{label}.json").write_text(
                json.dumps({"stats": stats, "rows": rows})
            )
            if mode == "save" and turn == 0:
                await warm_seed.save(client, out, identity)
            if mode == "restore":
                expected = json.loads((control / f"{label}.json").read_text())
                warm_seed.verify(rows, expected["rows"])


if __name__ == "__main__":
    asyncio.run(main())

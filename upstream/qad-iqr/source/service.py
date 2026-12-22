"""Serial arms with concurrent waves. Report observed counters once per wave."""

from serve_screen import stats, generate
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import json
import time
import hashlib
from chat_probe import probe

base = Path("advanced/bench")


def panel(d):
    def block(i, n):
        return f"Independent project {i}.\n" + "".join(
            f"// {i} build {j} has status {(j * 3 + i) % 13}\n" for j in range(n)
        )

    def wave(label, prompts, n):
        gate = Barrier(len(prompts))

        def run(p):
            gate.wait(timeout=15)
            return generate(p, n)

        before = stats()
        with ThreadPoolExecutor(len(prompts)) as ex:
            t = time.monotonic()
            rows = list(ex.map(run, prompts))
            wall = time.monotonic() - t
        after = stats()
        counters = {k: v - before[k] for k, v in after.items()}
        out = dict(
            label=label,
            seconds=wall,
            throughput=len(rows) * n / wall,
            counters=counters,
            first_ms=[r["first_text_s"] * 1000 for r in rows],
            input_tokens=[r["usage"]["prompt_tokens"] for r in rows],
            output_hash=[
                hashlib.sha256(r["output"].encode()).hexdigest() for r in rows
            ],
            prompt_hash=[r["prompt_sha"] for r in rows],
        )
        print(out, flush=True)
        (d / f"{label}.json").write_text(json.dumps(out, indent=2))
        assert counters["draft_accepted"] <= counters["draft_tokens"]

    generate("Coding example: record struct Point(", 48)
    wave(
        "coding",
        [
            "// C# O(n) shortest window with at least k distinct keys\npublic static int Window(int[] a,int k) {\n"
        ],
        192,
    )
    wave(
        "agent",
        [
            block(i, 12) + "Suggest the smallest safe retry plan. Output a JSON object."
            for i in range(4)
        ],
        96,
    )
    wave(
        "long",
        [
            block(i, 480) + "Write a concise C# method to reproduce these status codes."
            for i in (11, 12)
        ],
        96,
    )
    shared = block(21, 390)
    wave("first", [shared + "Summarize the failures."], 64)
    wave("follow", [shared + "Now provide a retry policy."], 64)
    probe(d)

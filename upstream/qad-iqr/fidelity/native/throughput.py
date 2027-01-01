"""Matched streaming waves. Report aggregate counters only across a complete wave."""

import concurrent.futures
import json
import statistics
import threading
import time
from pathlib import Path

import serve_screen as server

PROMPTS = [
    "Implement a C# bounded channel with one consumer, cancellation and a retry policy. Provide code only.",
    "Review this ASP.NET endpoint for transaction correctness and show the corrected code. public async Task Save(){await db.SaveChangesAsync();}",
    "Write unit tests for a case-insensitive dictionary in C# with xUnit.",
    "Explain the difference between ValueTask and Task with a minimal example.",
]


def inputs(label, n, round_id):
    if label == "shared":
        prefix = (
            "A C# project uses task scheduling, logging, metrics and unit tests. "
            "Preserve compatibility and reason about error handling. "
        ) * 7
        return [prefix + f"Case {i}. " + PROMPTS[i % 4] for i in range(n)]
    if label == "independent":
        return [
            "".join(
                f"case-{round_id}-{i} item-{j} uses port {(round_id * 351 + i * 771 + j * 19) % 4093}; "
                for j in range(35)
            )
            + PROMPTS[i % 4]
            for i in range(n)
        ]
    if label == "long":
        return [
            "".join(
                f"Service #{i}: job {j} has delay {j % 97} and retry index {round_id}.\n"
                for j in range(160)
            )
            + PROMPTS[i % 4]
            for i in range(n)
        ]
    raise ValueError(label)


def wave(dest, tag, prompts, tokens):
    gate = threading.Barrier(len(prompts) + 1, timeout=30)

    def worker(prompt):
        gate.wait()
        return server.generate(prompt, tokens)

    # Retain all server counters outside the timed window. Some builds
    # expose additional speculation and prefix metrics beyond stats().
    def snapshot(moment):
        with server.request("/metrics") as response:
            metrics = response.read().decode()
        (dest / f"{tag}.{moment}.metrics").write_text(metrics)
        return server.counters(metrics)

    before = snapshot("before")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        jobs = [ex.submit(worker, p) for p in prompts]
        start = time.monotonic()
        gate.wait()
        rows = [job.result() for job in jobs]
        elapsed = time.monotonic() - start
    counters = {k: v - before[k] for k, v in snapshot("after").items()}
    for row in rows:
        # Client-level global metrics overlap under concurrency.
        del row["acceptance"], row["counters"]
    assert 0 <= counters["draft_accepted"] <= counters["draft_tokens"]
    record = {
        "wall": elapsed,
        "counts": counters,
        "aggregate": len(rows) * tokens / elapsed,
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rows),
        "ttft_ms": 1000 * statistics.median(r["first_text_s"] for r in rows),
        "tpot_ms": 1000
        * statistics.median(
            (r["elapsed_s"] - r["first_text_s"]) / (tokens - 1) for r in rows
        ),
        "rows": rows,
    }
    with (dest / (tag + ".json")).open("x") as f:
        json.dump(record, f)
    print(tag, record["aggregate"], record["ttft_ms"], counters, flush=True)
    return [r["output"] for r in rows]


def measure(dest, rep):
    wave(dest, "warm", PROMPTS, 32)
    for n in (1, 4, 16, 32):
        wave(dest, f"shared{n}", inputs("shared", n, rep), 128)
    for n in (4, 32):
        wave(dest, f"unique{n}", inputs("independent", n, rep), 128)
    wave(dest, "long1", inputs("long", 1, rep), 128)
    wave(dest, "closing1", inputs("shared", 1, rep), 128)


def history(dest):
    x = inputs("long", 1, 51)
    wave(dest, "first", x, 64)
    wave(dest, "repeat", x, 64)
    wave(dest, "follow", [x[0] + " Now add cancellation."], 64)
    wave(dest, "solo", [PROMPTS[0]], 64)
    wave(dest, "mixed", PROMPTS, 64)
    wave(dest, "reversed", PROMPTS[::-1], 64)
    wave(dest, "mixed_again", PROMPTS, 64)
    # Teacher-force the same token IDs on target and speculative profiles.
    panel = json.loads(Path("benchmarks/behavior-panel.json").read_bytes())
    for index, rec in enumerate(panel[:4]):
        ids = rec["ids"]
        fixed = []
        for back in (8, 4, 2, 1):
            payload = {
                "model": "muse",
                "prompt": ids[:-back],
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 5,
                "ignore_eos": True,
            }
            with server.request("/v1/completions", payload) as r:
                result = json.load(r)
            fixed.append({"input": payload, "result": result})
        (dest / f"fixed{index}.json").write_text(json.dumps(fixed))


def main():
    import sys

    server.address = "http://127.0.0.1:" + sys.argv[1]
    dest = Path(sys.argv[2])
    for _ in range(90):
        try:
            with server.request("/health"):
                break
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("startup failed")
    if sys.argv[3] == "timing":
        measure(dest, int(sys.argv[4]))
    elif sys.argv[3] == "four":
        wave(dest, "warm", PROMPTS, 32)
        for rep in range(1, 7):
            wave(dest, f"independent{rep}", inputs("independent", 4, rep), 128)
    elif sys.argv[3] == "history":
        history(dest)
    elif sys.argv[3] == "apps":
        import tasks
        from behavior import run_rendered

        run_rendered(dest)
        tasks.infer(dest)
    else:
        raise ValueError(sys.argv[3])


if __name__ == "__main__":
    main()

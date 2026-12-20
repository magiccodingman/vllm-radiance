"""Bounded offline timing panel for vLLM 0.35 V2. Never installed in the server."""

import hashlib
import itertools
import json
import math
import os
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

ROOT = Path("/sys/bus/pci/devices/0000:18:00.0")
DRIVE = Path("/sys/class/block/nvme1n1/stat")


def describe(values):
    if not values:
        return None
    samples = sorted(values)
    return {
        "n": len(samples),
        "p50": statistics.median(samples),
        "p95": samples[math.ceil(len(samples) * 0.95) - 1],
        "mean": statistics.fmean(samples),
    }


def device_sample():
    try:
        return [
            int((ROOT / name).read_text())
            for name in ("gpu_busy_percent", "mem_busy_percent", "mem_info_vram_used")
        ]
    except OSError:
        return None


def disk():
    try:
        stats = [int(x) for x in DRIVE.read_text().split()]
        return (stats[0], stats[2] * 512, stats[3])
    except OSError:
        return None


@contextmanager
def timing(runner, enabled):
    """Bound event pairs and resolve once. Include submit gaps in device intervals."""
    import torch

    summary = {}
    if not enabled:
        yield summary
        return
    events = defaultdict(list)

    def measure(instance, method, key):
        original = getattr(instance, method)

        def wrapped(*args, **kwargs):
            if len(events[key]) >= 256:
                return original(*args, **kwargs)
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            out = original(*args, **kwargs)
            b.record()
            events[key].append((a, b))
            return out

        return patch.object(instance, method, wrapped)

    with ExitStack() as stack:
        stack.enter_context(
            measure(runner.cudagraph_manager, "run_fullgraph", "target_replay")
        )
        stack.enter_context(measure(runner.speculator, "propose", "draft_total"))
        if runner.speculator.query_cudagraph_manager is not None:
            stack.enter_context(
                measure(
                    runner.speculator.query_cudagraph_manager,
                    "run_fullgraph",
                    "draft_replay",
                )
            )
        yield summary
    torch.cuda.synchronize()
    for key, pairs in events.items():
        summary[key] = describe([a.elapsed_time(b) for a, b in pairs])


def summarize(events, first_count, output_count):
    if not events or output_count < first_count:
        raise ValueError("missing token deliveries")
    duration = events[-1] - events[0]
    return {
        "ttft": events[0],
        "finish_s": events[-1],
        "first_count": first_count,
        "tokens": output_count,
        "decode_tps": (output_count - first_count) / duration if duration > 0 else None,
        "delivery_gap_ms": describe(
            [1000 * (b - a) for a, b in itertools.pairwise(events)]
        ),
    }


def serve(llm, metrics, delta, reads, name, messages, limit, schema=None, timed=False):
    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    sched = core.scheduler
    queues = [
        sched.waiting,
        sched.kv_holding_waiting,
        sched.async_kv_waiting,
        sched.deferred_waiting,
    ]
    trace = os.getenv("IQR_CEILING") == "trace-ceiling"
    if trace:
        import tier
        tier.reset()
    peaks = {"running": 0, "decode": 0, "waiting": 0, "kv": 0}
    ticks = defaultdict(list)
    counts = {}
    rows = {}
    devices = []
    overlap = 0.0
    read_start, phys_start, before = reads(), disk(), metrics()
    torch.cuda.reset_peak_memory_stats()
    with timing(runner, timed) as event_ms:
        params = SamplingParams(
            temperature=0,
            max_tokens=limit,
            structured_outputs=StructuredOutputsParams(json=schema) if schema else None,
        )
        cpu = time.process_time()
        start = time.perf_counter()
        for idx, conv in enumerate(messages):
            prompt = llm._preprocess_chat_one(
                conv, chat_template_kwargs={"enable_thinking": False}
            )
            engine.add_request(f"{name}-{idx}", prompt, params)
        rendered = time.perf_counter() - start
        last = -1
        while engine.has_unfinished_requests():
            decoding = sum(r.num_output_tokens > 0 for r in sched.running)
            peaks["running"] = max(peaks["running"], len(sched.running))
            peaks["waiting"] = max(peaks["waiting"], sum(map(len, queues)))
            peaks["decode"] = max(peaks["decode"], decoding)
            peaks["kv"] = max(peaks["kv"], sched.kv_cache_manager.usage)
            t = time.perf_counter()
            outputs = engine.step()
            after = time.perf_counter()
            if decoding == len(messages):
                overlap += after - t
            elapsed = after - start
            if elapsed - last > 0.2:
                sample = device_sample()
                if sample is not None:
                    devices.append(sample)
                last = elapsed
            for request in outputs:
                if not request.outputs:
                    continue
                item = request.outputs[0]
                key = request.request_id
                size = len(item.token_ids)
                if size > counts.get(key, 0):
                    ticks[key].append(elapsed)
                    if key not in counts:
                        rows[key] = {"first_count": size}
                    counts[key] = size
                if request.finished:
                    row = rows[key]
                    row.update(summarize(ticks[key], row["first_count"], size))
                    row.update(
                        prompt=len(request.prompt_token_ids),
                        cached=request.num_cached_tokens,
                        reason=item.finish_reason,
                        sha256=hashlib.sha256(item.text.encode()).hexdigest(),
                        excerpt=item.text[:170],
                    )
                    if schema:
                        try:
                            obj = json.loads(item.text)
                            row["schema_ok"] = (
                                list(obj) == ["issue"]
                                and obj["issue"]
                                in schema["properties"]["issue"]["enum"]
                            )
                        except (ValueError, TypeError):
                            row["schema_ok"] = False
        wall = time.perf_counter() - start
        cpu = time.process_time() - cpu
    assert len(rows) == len(messages)
    phys_end = disk()
    result = {
        "name": name,
        "requests": rows,
        "stats": delta(before),
        "maxima": peaks,
        "full_overlap_s": overlap,
        "wall": wall,
        "cpu_seconds": cpu,
        "render_enqueue_s": rendered,
        "wall_tps": sum(r["tokens"] for r in rows.values()) / wall,
        "ttft": describe([r["ttft"] for r in rows.values()]),
        "process_read_bytes": reads() - read_start,
        "device_reads_bytes_ms": [b - a for a, b in zip(phys_start, phys_end)]
        if phys_start and phys_end
        else None,
        "gpu": describe([s[0] for s in devices]),
        "memory_busy": describe([s[1] for s in devices]),
        "vram": max((s[2] for s in devices), default=None),
        "peak_torch": torch.cuda.max_memory_allocated(),
        "event_ms": event_ms,
    }
    print("IQWORK", json.dumps(result), flush=True)
    if os.getenv("IQR_MIGRATE") == "on":
        import tier

        tier.stats(name)
    if trace:
        tier.dump(name)
    return result


def panel(llm, metrics, delta, reads):
    def wave(name, texts, limit, **kwargs):
        return serve(
            llm,
            metrics,
            delta,
            reads,
            name,
            [[{"role": "user", "content": t}] for t in texts],
            limit,
            **kwargs,
        )

    coding = "Write a C# function to validate a balanced sequence of parentheses. Include tests."
    review = "Review this C# method for thread safety. Explain the race and provide a fixed implementation with a short test. static Dictionary<string,int> hits=new(); static void Hit(string key) { hits[key]=hits.GetValueOrDefault(key)+1; }"
    wave("warm", ["Add 19 and 27."] * 2, 32)
    if os.getenv("IQR_SYNC_TEST") == "1":
        import torch

        core = llm.llm_engine.engine_core.engine_core
        manager = core.model_executor.driver_worker.worker.model_runner.cudagraph_manager
        original = manager.run_fullgraph

        def bracket(desc):
            if sync_before:
                torch.cuda.current_stream().synchronize()
            result = original(desc)
            if sync_after:
                torch.cuda.current_stream().synchronize()
            return result

        for idx, mode in enumerate(("none", "before", "after", "both", "none", "before")):
            sync_before = mode in ("before", "both")
            sync_after = mode in ("after", "both")
            with patch.object(manager, "run_fullgraph", bracket):
                wave(f"{idx}-{mode}", [coding], 384, timed=True)
                wave(f"{idx}-{mode}-plain", [coding], 384)
        return
    if os.getenv("IQR_MARKS") == "1":
        from clock_marks import observe

        core = llm.llm_engine.engine_core.engine_core
        manager = core.model_executor.driver_worker.worker.model_runner.cudagraph_manager
        for name, small in [("short", True), ("full", False)]:
            policy = nullcontext() if small else patch("graph_window.pick", return_value=False)
            with policy, observe(manager):
                wave(name, [coding], 192, timed=True)
        return
    density = os.getenv("IQR_DENSITY") == "1"
    candidate = os.getenv("IQR_GLOBAL") == "1"
    if candidate or density or os.getenv("IQR_SWEEP") == "1":
        # Sub-block histories avoid prefix hits when repeating prompts.
        levels = (1, 2, 4, 8, 12, 16) if density else (1, 2, 4, 8)
        slots = os.getenv("IQR_CEILING") == "slots-ceiling"
        bracket_wait = os.getenv("IQR_CEILING") == "bracket-ceiling" or bool(os.getenv("IQR_HISTORY"))
        if bracket_wait:
            import torch

            core = llm.llm_engine.engine_core.engine_core
            target = core.model_executor.driver_worker.worker.model_runner.cudagraph_manager
            replay = target.run_fullgraph

            def wait_for_replay(desc):
                result = replay(desc)
                torch.cuda.current_stream().synchronize()
                return result

            levels = (1, 8, 16, 1) if os.getenv("IQR_HISTORY") else (1, 8, 1)
        scale = os.getenv("IQR_CEILING") == "scale-ceiling"
        agents = os.getenv("IQR_CEILING") == "agents-ceiling"
        if agents and not bracket_wait:
            last_wave = {0:8,1024:16,1536:16,2048:16,2304:20,3328:24}[int(os.environ["IQR_HOST_ROWS"])]
            levels = sorted({1,8,last_wave})
        if scale:
            hosted = int(os.environ["IQR_HOST_ROWS"])
            last_wave = 24 if hosted >= 4096 else 20 if hosted >= 3072 else 16
            levels = (1, 4, 8, 12, 16, 20)
            if last_wave == 24:
                levels += (24,)
        if slots:
            levels = (8, 12, 16)
        for panel_idx, c in enumerate(levels):
            texts = [
                f"Implement a thread-safe C# counter for tenant {i} using ConcurrentDictionary. Give xUnit tests including races. Use class Count{c}."
                for i in range(c)
            ]
            if bracket_wait:
                name = f"p{panel_idx}-c{c}"
                wave(f"{name}-warm", texts, 48)
                for n, wait in enumerate((False, True, True, False)):
                    fn = wait_for_replay if wait else replay
                    with patch.object(target, "run_fullgraph", fn):
                        wave(f"{name}-{n}-wait{int(wait)}", texts, 256)
                continue
            wave(f"warm-c{c}", texts, 48)
            wave(f"coding-c{c}", texts, 256)
            if candidate and (c == (12 if slots else 8) or ((scale or agents) and c == last_wave)):
                for repeat in (2, 3):
                    wave(f"coding-c{c}-{repeat}", texts, 256)
        if slots or bracket_wait:
            return
        wave("warm-review", [review], 48)
        wave("review", [review], 512)
        wave("coding", [coding], 768)
        if os.getenv("IQR_CEILING") in ("trace-ceiling", "tier-ceiling", "migrate-ceiling", "stage-ceiling", "scale-ceiling"):
            wave("held", ["Write a PostgreSQL migration for a multitenant billing system with retries.",
                          "Explain why merge sort is stable and provide Python tests.",
                          "Plan the steps to diagnose a dropped work item in a distributed queue.",
                          "Review a deployment where replicas share a single log file. Explain risks."], 256)
            return
        if agents and os.getenv("IQR_LONG_TIER"):
            return
        if candidate:
            if os.getenv("IQR_CEILING"):
                from verification import capture_target

                wave("timed-coding", [coding], 768, timed=True)
                core = llm.llm_engine.engine_core.engine_core
                with capture_target(core.model_executor.driver_worker.worker.model_runner):
                    wave("profile-coding", [coding], 96)
            return
        wave("timed-coding", [coding], 768, timed=True)
        if density:
            from verification import capture_target

            core = llm.llm_engine.engine_core.engine_core
            runner = core.model_executor.driver_worker.worker.model_runner
            with capture_target(runner):
                wave("profile-coding", [coding], 96)
        return
    wave("coding", [coding], 768)
    wave("review", [review], 512)
    wave("timed-coding", [coding], 768, timed=True)
    jobs = [
        f"Implement a thread-safe C# counter for tenant {i} using ConcurrentDictionary. Give xUnit tests including races."
        for i in range(8)
    ]
    for c in (1, 2, 4, 8):
        wave(f"coding-c{c}", [x + f" Use class Count{c}." for x in jobs[:c]], 256)
    if os.getenv("IQR_SERVE") != "1":
        return
    repo = "\n".join(
        f"public static int Read{i}(int[] counts) => counts[{i}];" for i in range(420)
    )
    for turn in range(2):
        wave(
            f"repo-{turn}",
            [
                f"Review the following C# helpers.\n{repo}\nReview Read{i * 100} for bounds safety and give a fix. Revision {turn}."
                for i in range(4)
            ],
            256,
        )
    schema = {
        "type": "object",
        "properties": {"issue": {"type": "string", "enum": ["race", "bounds", "none"]}},
        "required": ["issue"],
        "additionalProperties": False,
    }
    texts = [
        'Classify int Get(int[] a) => a[a.Length]; Output JSON with the single field "issue": "race", "bounds" or "none".'
    ]
    wave("json-free", texts, 64)
    wave("json-first", texts, 64, schema=schema)
    wave("json-warm", texts, 64, schema=schema)
    tool_turn(llm)


def tool_turn(llm):
    """Local fixture only. Parse a generated call and return a fixed test result."""
    from vllm import SamplingParams
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Return test results for one suite.",
                "parameters": {
                    "type": "object",
                    "properties": {"suite": {"type": "string"}},
                    "required": ["suite"],
                },
            },
        }
    ]
    messages = [
        {
            "role": "user",
            "content": "Call run_tests on suite CounterTests. Then summarize the failures in a sentence.",
        }
    ]
    request = ChatCompletionRequest(model="iq5r", messages=messages, tools=tools)
    parser = Qwen4EngineToolParser(llm.get_tokenizer(), request.tools)

    def ask():
        start = time.perf_counter()
        out = llm.chat(
            messages,
            tools=tools,
            sampling_params=SamplingParams(
                temperature=0, max_tokens=128, skip_special_tokens=False
            ),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )[0].outputs[0]
        return {
            "text": out.text,
            "tokens": len(out.token_ids),
            "wall": time.perf_counter() - start,
        }

    raw = ask()
    info = parser.extract_tool_calls(raw["text"], request)
    ok = len(info.tool_calls) == 1
    if ok:
        call = info.tool_calls[0].function
        try:
            args = json.loads(call.arguments)
        except (ValueError, TypeError):
            args = None
        ok = call.name == "run_tests" and args == {"suite": "CounterTests"}
    print("IQTOOL", json.dumps({"call": raw, "parsed": ok}), flush=True)
    if ok:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_fixture",
                            "type": "function",
                            "function": {
                                "name": "run_tests",
                                "arguments": call.arguments,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_fixture",
                    "content": "CounterTests: 17 passed, 2 failed. Failures: MissingKey, LostUpdate.",
                },
            ]
        )
        print("IQTOOL", json.dumps({"reply": ask()}), flush=True)


def interleave(llm, metrics, delta, reads):
    """Within one live prompt, balance launch waits against time trends."""
    import torch

    manager = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.cudagraph_manager
    original = manager.run_fullgraph
    samples = []

    def launch(desc):
        i = len(samples) % 8
        mode = min(i, 7 - i)
        stream = torch.cuda.current_stream()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        start = time.perf_counter()
        if mode & 1:
            stream.synchronize()
        result = original(desc)
        if mode & 2:
            stream.synchronize()
        b.record()
        samples.append((mode, a, b, time.perf_counter() - start))
        return result

    with patch.object(manager, "run_fullgraph", launch):
        serve(llm, metrics, delta, reads, "alternating",
              [[{"role": "user", "content": "Write a C# function to validate a balanced sequence of parentheses. Include tests."}]], 768)
    torch.cuda.synchronize()
    print("IQWAIT", json.dumps([[mode, a.elapsed_time(b), host * 1000]
                                for mode, a, b, host in samples]), flush=True)

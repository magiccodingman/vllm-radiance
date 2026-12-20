"""Time IQ5R via the in-process vLLM engine, without HTTP or text streaming."""

import json
import os
import random
import time
from collections import Counter

import iqr_loader  # noqa: F401
import torch
from vllm import LLM, SamplingParams

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
fp8_draft = os.getenv("IQR_FP8_DRAFT") == "1"
quark = os.getenv("IQR_QUARK") == "1"
graph = os.environ.get("IQR_GRAPH") == "1"
draft = os.environ.get("IQR_DFLASH") == "1"
width = int(os.getenv("IQR_WIDTH", "3"))
panel = os.getenv("IQR_PANEL") == "1"
work = os.getenv("IQR_WORK") == "1"
prefill = os.getenv("IQR_PREFILL") == "1"
budget = int(os.getenv("IQR_BATCH", "2048"))
if budget not in (2048, 4096):
    raise ValueError("unsupported prefill budget")
capacity = os.getenv("IQR_CAPACITY") == "1"
long_run = capacity and os.getenv("IQR_LONG") == "1"
if capacity and not (graph and draft and panel):
    raise ValueError("capacity screen requires draft, graph and panel")
more_kv = os.getenv("IQR_MORE_KV") == "1"
if more_kv and not ((long_run or work) and width == 3 and budget == 2048):
    raise ValueError("larger cache requires width-three long-context or workload trial")
context = 16384 if work else 32768 if capacity or prefill else 8192
if long_run:
    context = 328576 if more_kv else -1
kv_mib = 4608 if more_kv else 4096 if capacity else 3072 if prefill else 2560
sizes = (1, 2, 4, 8) if capacity else (1, 2, 4)
global_trial = os.getenv("IQR_GLOBAL") == "1"
ceiling = os.getenv("IQR_CEILING")
if ceiling == "slots-ceiling":
    assert global_trial and more_kv
    # Short requests only. Reduce prefill workspace to test more KV slots.
    sizes = (1, 2, 4, 8, 12)
    kv_mib = 5248
    budget = 1024
if ceiling == "scale-ceiling":
    rows = int(os.environ["IQR_HOST_ROWS"])
    kv_mib = {1024: 6144, 2048: 7680, 3072: 9472, 4096: 11264}[rows]
    sizes = (1, 2, 4, 8, 12, 16)
    if rows >= 3072:
        sizes += (20,)
    if rows >= 4096:
        sizes += (24,)
if ceiling == "agents-ceiling":
    rows = int(os.environ["IQR_HOST_ROWS"])
    kv_mib, slots = {0:(4608,8),1024:(7168,16),1536:(7808,16),2048:(8192,16),2304:(8960,20),3328:(10752,24)}[rows]
    sizes = tuple(i for i in (1,2,4,8,12,16,20,24) if i <= slots)
    if os.getenv("IQR_BULK"):
        assert rows == 2048
        kv_mib = 7680
        budget = 4096
if global_trial:
    context = 16384 if ceiling in ("short-ceiling", "fast-ceiling") else 262144
elif os.getenv("IQR_DENSITY") == "1":
    # One fixed scheduler for short bursts and long-context headroom.
    context = 262144
    sizes = (1, 2, 4, 8, 12, 16)
block = 2304 if draft and width in (5, 7) else None
if os.getenv("IQR_SWEEP") == "1":
    # Keep W3/5/7 on identical blocks. W4 needs a multiple of ten.
    block = 2240 if width == 4 else 2304
    assert block % (2 * (width + 1)) == 0
llm = LLM(
    **(
        {"prefix_cache_retention_interval": 16 * 2176}
        if os.getenv("IQR_PERIODIC") == "1"
        else {}
    ),
    block_size=block,
    disable_log_stats=not panel,
    speculative_config={
        "model": "/draft",
        "method": "dflash",
        **({"quantization": "fp8_per_tensor"} if fp8_draft else {}),
        "num_speculative_tokens": width,
        "draft_tensor_parallel_size": 1,
        "attention_backend": "TRITON_ATTN",
        "draft_load_config": {"load_format": "safetensors"},
    }
    if draft
    else None,
    model="/model",
    trust_remote_code=True,
    tokenizer_mode="qwen4",
    language_model_only=True,
    load_format="safetensors" if quark else "iq5r_preview",
    dtype="bfloat16",
    enforce_eager=not graph,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [(width + 1) * n for n in sizes]
        if draft
        else [1, 2, 4],
    }
    if graph
    else {},
    max_model_len=context,
    max_num_seqs=max(sizes),
    max_num_batched_tokens=budget,
    kv_cache_dtype=os.getenv("IQR_KV", "fp8"),
    kv_cache_memory_bytes=kv_mib * 1024**2,
    attention_backend="TRITON_ATTN",
    engram_config={
        "cpu_offload": True,
        "disk_offload": True,
        "disk_offload_reader": "io_uring",
        "disk_offload_threads": int(os.getenv("IQR_READER_THREADS", "16")),
    },
    hf_overrides={}
    if quark
    else {"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}},
)


if draft and os.getenv("IQR_INSPECT") == "1":
    driver = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker
    drafter = driver.worker.model_runner.speculator.model
    layers = Counter()
    for name, module in drafter.named_modules():
        weight = getattr(module, "weight", None)
        if weight is not None and weight.ndim == 2:
            method = getattr(module, "quant_method", None)
            layers[(name.split(".")[-1], str(weight.dtype), type(method).__name__)] += 1
    print("IQDRAFT", json.dumps([(*key, n) for key, n in layers.items()]), flush=True)
    if fp8_draft and not any("float8" in key[1] for key in layers):
        raise RuntimeError("No FP8 draft matrices were observed")


def reads():
    with open("/proc/self/io") as src:
        return int(
            next(line.split()[1] for line in src if line.startswith("read_bytes:"))
        )


def run(length, c, seed, output_tokens=128, phase="baseline"):
    prompts = []
    for i in range(c):
        r = random.Random(seed + c * 100 + i + length)
        prompts.append(
            {
                "prompt_token_ids": [
                    r.randrange(1000, 30000) for _ in range(length - output_tokens)
                ]
            }
        )
    if phase.startswith("shared"):
        # Leave 15,488 independent tokens per branch after a common repo.
        # Keep branch history stable but change the last 512 tokens on follow-up.
        common = random.Random(420001).choices(range(1000, 30000), k=112000)
        for i, prompt in enumerate(prompts):
            ids = prompt["prompt_token_ids"]
            if phase == "shared-prime" and os.getenv("IQR_ALIGNED") == "1":
                assert len(ids) == len(common)
            else:
                assert len(ids) >= len(common) + 512
            ids[: len(common)] = common
            if phase == "shared-followup":
                ids[-512:] = random.Random(430000 + i).choices(
                    range(1000, 30000), k=512
                )
    engine = llm.llm_engine
    samples = {}
    if capacity:
        sched = engine.engine_core.engine_core.scheduler
        queues = [
            sched.waiting,
            sched.kv_holding_waiting,
            sched.async_kv_waiting,
            sched.deferred_waiting,
        ]
        samples = {"running": 0, "waiting": 0, "decode": 0, "kv": 0, "queue_seconds": 0}
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=output_tokens)
    overlap = 0.0
    first = {}
    results = {}
    before = metrics()
    io_start = reads()
    start = time.perf_counter()
    for i, prompt in enumerate(prompts):
        engine.add_request(f"{seed}-{length}-{c}-{i}", prompt, params)
    while engine.has_unfinished_requests():
        decoding = capacity and sum(r.num_output_tokens > 0 for r in sched.running) == c
        step_start = time.perf_counter()
        outputs = engine.step()
        if decoding:
            overlap += time.perf_counter() - step_start
        now = time.perf_counter() - start
        if capacity:
            waiting = sum(map(len, queues))
            samples["waiting"] = max(samples["waiting"], waiting)
            if waiting:
                samples["queue_seconds"] = now
            samples["running"] = max(samples["running"], len(sched.running))
            samples["decode"] = max(
                samples["decode"], sum(r.num_output_tokens > 0 for r in sched.running)
            )
            samples["kv"] = max(samples["kv"], sched.kv_cache_manager.usage)
        for output in outputs:
            if not output.outputs or not output.outputs[0].token_ids:
                continue
            key = output.request_id
            count = len(output.outputs[0].token_ids)
            first.setdefault(key, (now, count))
            if output.finished:
                t, n = first[key]
                assert (
                    count == output_tokens
                    and len(output.prompt_token_ids) == length - output_tokens
                )
                results[key] = [
                    t,
                    now,
                    n,
                    (count - n) / (now - t),
                    output.num_cached_tokens,
                ]
    assert len(results) == c
    wall = time.perf_counter() - start
    print(
        "IQRESULT",
        json.dumps(
            {
                "seed": seed,
                "batch": budget,
                "read_bytes": reads() - io_start,
                "sampled": samples,
                "all_decoding_step_seconds": overlap,
                "stats": delta(before),
                "width": width if draft else 0,
                "graph": graph,
                "draft": draft,
                "length": length,
                "c": c,
                "wall": wall,
                "phase": phase,
                "reserved_output": output_tokens,
                "kv_mib": kv_mib,
                "tps": output_tokens * c / wall,
                "rows": results,
                "peak": torch.cuda.max_memory_allocated(),
            }
        ),
        flush=True,
    )


def metrics():
    if not panel:
        return {}
    result = {}
    for metric in llm.get_metrics():
        if metric.name == "vllm:num_preemptions":
            result["preemptions"] = int(metric.value)
        if metric.name.startswith("vllm:spec_decode_num_"):
            name = metric.name.split("_num_")[-1]
            if name == "verified_tokens_per_pos":
                continue  # individual labelled counters, not a single total
            if hasattr(metric, "values"):
                result.update(
                    {f"{name}_{i}": int(v) for i, v in enumerate(metric.values)}
                )
            else:
                result[name] = int(metric.value)
    return result


def delta(before):
    return {k: v - before.get(k, 0) for k, v in metrics().items()}


def chat(name, prompt, limit, tools=None):
    before = metrics()
    start = time.perf_counter()
    request = llm.chat(
        [{"role": "user", "content": prompt}],
        sampling_params=SamplingParams(temperature=0, max_tokens=limit),
        tools=tools,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )[0]
    wall = time.perf_counter() - start
    out = request.outputs[0]
    print(
        "IQCHAT",
        json.dumps(
            {
                "name": name,
                "width": width if draft else 0,
                "wall": wall,
                "tokens": len(out.token_ids),
                "prompt": len(request.prompt_token_ids),
                "finish": out.finish_reason,
                "text": out.text,
                "stats": delta(before),
            }
        ),
        flush=True,
    )


if prefill or ceiling == "causal-ceiling":
    # Count model calls after warm-up, without synchronizing GPU tensors.
    calls = Counter()
    if os.getenv("IQR_COUNT_DENSE") == "1":
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl

        original = Qwen4ExpQSAImpl.forward_dense

        def counted(self, *args, **kwargs):
            calls[kwargs["max_query_len"]] += 1
            return original(self, *args, **kwargs)

        Qwen4ExpQSAImpl.forward_dense = counted

if global_trial:
    from workload import panel as workload_panel

    assert llm.llm_engine.vllm_config.cache_config.block_size == 2176
    if ceiling == "early-ceiling":
        from workload import interleave

        for _ in range(3):
            interleave(llm, metrics, delta, reads)
        raise SystemExit(0)
    workload_panel(llm, metrics, delta, reads)
    if ceiling in ("reader8-ceiling", "reader16-ceiling", "causal-ceiling"):
        if ceiling == "reader16-ceiling":
            from workload import interleave

            interleave(llm, metrics, delta, reads)
        for seed, length, n in [(380010, 8192, 4), (380020, 32768, 2), (380030, 8192, 4), (380040, 32768, 2)]:
            if ceiling == "causal-ceiling":
                calls.clear()
            run(length, n, seed, 128, "parallel-prefill")
            if ceiling == "causal-ceiling":
                print("IQDENSE", seed, dict(calls), flush=True)
    if ceiling == "agents-ceiling":
        if os.getenv("IQR_HISTORY"):
            # Keep total lengths fixed. Give the earliest job enough work to
            # remain in decode while independent peers are prefilling.
            for length, n in [(32768, 8), (65536, 6), (128000, 4), (262144, 2)]:
                run(length, n, 380000 if length == 262144 else 410000, 2048, "long-output")
            raise SystemExit(0)
        from mix import panel as mixed_panel

        mixed_panel(llm,metrics,delta,reads,slots)
        if os.getenv("IQR_LONG_TIER"):
            from pathlib import Path

            def memory(label):
                status = Path("/proc/self/status").read_text().splitlines()
                record = {s.split(":")[0]:int(s.split()[1]) for s in status
                          if s.startswith(("VmRSS:", "RssAnon:", "VmLck:", "VmPin:", "VmSwap:"))}
                record["device_bytes"]=torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0]
                print("IQMEM",label,json.dumps(record),flush=True)

            memory("start")
            if os.getenv("IQR_BULK"):
                run(8192, 8, 430020, 256, "parallel-8k")
                run(32768, 4, 430030, 256, "parallel-32k")
                panel_lengths = [(65536,6),(128000,4)]
            else:
                panel_lengths = [(8192,12),(32768,8),(65536,6),(128000,4)]
            for length,n in panel_lengths:
                run(length,n,410000,512,"independent")
                memory(str(length))
            run(128000,1,420000,512,"shared-prime")
            for phase in ("shared-branches","shared-followup"):
                run(128000,8,420000,512,phase)
            run(262144,2,380000,512,"stretch")
            memory("stretch")
            mixed_panel(llm,metrics,delta,reads,slots)
        raise SystemExit(0)
    if ceiling in ("migrate-ceiling", "tier-ceiling", "stage-ceiling"):
        run(8192, 1, 430010, 128, "prefill-8k")
    if ceiling == "scale-ceiling":
        run(8192, 1, 430010, 128, "prefill-8k")
        run(8192, 8, 430020, 256, "parallel-8k")
        run(32768, 4, 430030, 256, "parallel-32k")
    if ceiling == "stage-ceiling":
        run(8192, 8, 430020, 256, "parallel-8k")
        from staging import pool

        print("IQSTAGED",pool.calls,pool.hits,pool.total,flush=True)
    if ceiling == "window-ceiling":
        run(16640, 1, 420101, 512, "cross-window")
        run(8192, 1, 390000, 128, "short-again")
    if ceiling:
        raise SystemExit(0)
    if os.getenv("IQR_RECHECK") == "1":
        run(32768, 1, 391000, 128, "between")
        workload_panel(llm, metrics, delta, reads)
        raise SystemExit(0)
    final_panel = os.getenv("IQR_FINAL_PANEL") == "1"
    if final_panel:
        run(128000, 2, 410000, 512, "independent")
    run(128000, 1, 420000, 512, "shared-prime")
    for phase in ("shared-branches", "shared-followup"):
        run(128000, 4, 420000, 512, phase)
    run(262144, 1, 380000, 128, "stretch")
    if final_panel:
        print("IQAFTERLONG", flush=True)
        workload_panel(llm, metrics, delta, reads)
    raise SystemExit(0)

if work:
    from workload import panel as workload_panel

    workload_panel(llm, metrics, delta, reads)
    raise SystemExit(0)

if prefill:
    for seed, length in [
        (390000, 8192),
        (391000, 32768),
        (392000, 8192),
        (393000, 32768),
        (394000, 8192),
    ]:
        run(length, 1, seed)
        print("IQDENSE", seed, dict(calls), flush=True)
        calls.clear()
    raise SystemExit(0)

if long_run and os.getenv("IQR_BOUNDARY") == "1":
    # Reuse the same engine and resident caches across waves.
    run(128000, 3, 410000, 512, "independent")
    run(112512, 1, 420000, 512, "shared-prime")
    for phase in ("shared-branches", "shared-followup"):
        run(128000, 6, 420000, 512, phase)
    raise SystemExit(0)

if long_run and os.getenv("IQR_SHARED") == "1":
    # Leave no private suffix between the common prefix and its state.
    prime_length = 112512 if os.getenv("IQR_ALIGNED") == "1" else 128000
    run(prime_length, 1, 420000, 512, "shared-prime")
    branches = 5 if os.getenv("IQR_FIVE") == "1" else 4
    for phase in ("shared-branches", "shared-followup"):
        run(128000, branches, 420000, 512, phase)
    raise SystemExit(0)

if long_run and os.getenv("IQR_AGENTS") == "1":
    for phase in ("fresh", "repeat"):
        run(128000, 2, 410000, 512, phase)
    raise SystemExit(0)

if long_run:
    limit = llm.llm_engine.model_config.max_model_len
    print("IQLIMIT", limit, flush=True)
    for length, c in [(32768, 4), (65536, 1), (65536, 2), (131072, 1), (262144, 1)]:
        if length <= limit:
            run(length, c, 380000)
    raise SystemExit(0)

if capacity:
    for length, c in (
        (8192, 1),
        (8192, 2),
        (8192, 4),
        (8192, 8),
        (32768, 1),
        (32768, 2),
    ):
        run(length, c, 370000)
    raise SystemExit(0)

if panel:
    for seed in (360000, 350000, 360000, 350000):
        run(8192, 1, seed)
    chat("chat", "What is 19 plus 27?", 64)
    chat(
        "tool",
        "Call get_weather for Seattle.",
        128,
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get local weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    chat(
        "coding",
        "Write a C# function to validate a balanced sequence of parentheses. Include tests.",
        768,
    )
    chat(
        "review",
        "Review this C# method for thread safety. Explain the race and provide a fixed implementation with a short test. static Dictionary<string,int> hits=new(); static void Hit(string key) { hits[key]=hits.GetValueOrDefault(key)+1; }",
        512,
    )
    raise SystemExit(0)

for seed in (360000, 350000):
    for length, c in ((1024, 1), (1024, 4), (8192, 1)):
        run(length, c, seed)

for prompt in [
    "The capital of France is",
    "In C#, to reverse a string using LINQ, write",
]:
    print(
        "IQTEXT",
        repr(
            llm.generate(
                [prompt], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False
            )[0]
            .outputs[0]
            .text
        ),
        flush=True,
    )

"""Time IQ5R via the in-process vLLM engine, without HTTP or text streaming."""

import json
import os
import random
import time

import iqr_loader  # noqa: F401
import torch
from vllm import LLM, SamplingParams

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
graph = os.environ.get("IQR_GRAPH") == "1"
draft = os.environ.get("IQR_DFLASH") == "1"
llm = LLM(
    speculative_config={
        "model": "/draft",
        "method": "dflash",
        "num_speculative_tokens": 3,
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
    load_format="iq5r_preview",
    dtype="bfloat16",
    enforce_eager=not graph,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [4, 8, 16] if draft else [1, 2, 4],
    }
    if graph
    else {},
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    kv_cache_dtype="fp8",
    kv_cache_memory_bytes=2684354560,
    attention_backend="TRITON_ATTN",
    engram_config={
        "cpu_offload": True,
        "disk_offload": True,
        "disk_offload_reader": "io_uring",
    },
    hf_overrides={"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}},
)


def run(length, c, seed):
    prompts = []
    for i in range(c):
        r = random.Random(seed + c * 100 + i + length)
        prompts.append(
            {
                "prompt_token_ids": [
                    r.randrange(1000, 30000) for _ in range(length - 128)
                ]
            }
        )
    engine = llm.llm_engine
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=128)
    first = {}
    results = {}
    start = time.perf_counter()
    for i, prompt in enumerate(prompts):
        engine.add_request(f"{seed}-{length}-{c}-{i}", prompt, params)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter() - start
        for output in outputs:
            if not output.outputs or not output.outputs[0].token_ids:
                continue
            key = output.request_id
            count = len(output.outputs[0].token_ids)
            first.setdefault(key, (now, count))
            if output.finished:
                t, n = first[key]
                assert count == 128 and len(output.prompt_token_ids) == length - 128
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
                "graph": graph,
                "draft": draft,
                "length": length,
                "c": c,
                "wall": wall,
                "tps": 128 * c / wall,
                "rows": results,
                "peak": torch.cuda.max_memory_allocated(),
            }
        ),
        flush=True,
    )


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

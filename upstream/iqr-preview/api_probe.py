"""Loopback-only vLLM OpenAI serving screen inside the isolated preview container."""

import asyncio
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

from workload import describe

URL = "http://127.0.0.1:18085"
CODE = (
    "Write a C# function to validate a balanced sequence of parentheses. Include tests."
)


def arguments():
    width = int(os.environ["IQR_WIDTH"])
    assert width == 3
    balanced = os.getenv("IQR_BALANCED_HTTP") == "1"
    bulk = os.getenv("IQR_BULK") == "1"
    ram = os.getenv("IQR_RAM_HTTP") == "1"
    spec = {
        "model": "/draft",
        "method": "dflash",
        "num_speculative_tokens": width,
        "draft_tensor_parallel_size": 1,
        "attention_backend": "TRITON_ATTN",
        "draft_load_config": {"load_format": "safetensors"},
    }
    graph = {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [4, 8, 16, 32, 48, 64] if ram else [4, 8, 16, 32],
    }
    engram = {
        "cpu_offload": True,
        "disk_offload": True,
        "disk_offload_reader": "io_uring",
    }
    return [
        "--host",
        "127.0.0.1",
        "--port",
        "18085",
        "--model",
        "/model",
        "--served-model-name",
        "iq5r",
        "--load-format",
        "iq5r_preview",
        "--trust-remote-code",
        "--tokenizer-mode",
        "qwen4",
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8",
        "--kv-cache-memory-bytes",
        str((7680 if bulk else 7808 if ram else 4608 if balanced else 4096) * 1024**2),
        "--block-size",
        "2176" if balanced else "2304",
        "--max-model-len",
        "262144" if balanced else "16384",
        *(["--prefix-cache-retention-interval", "34816"] if balanced else []),
        "--max-num-seqs",
        "16" if ram else "8",
        "--max-num-batched-tokens",
        "4096" if bulk else "2048",
        "--attention-backend",
        "TRITON_ATTN",
        "--speculative-config",
        json.dumps(spec),
        "--compilation-config",
        json.dumps(graph),
        "--engram-config",
        json.dumps(engram),
        "--hf-overrides",
        json.dumps({"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}}),
    ]


async def completion(client, text, limit, stream, model="iq5r"):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    start = time.perf_counter()
    times = []
    parts = []
    reason = None
    usage = None
    if stream:
        body["stream_options"] = {"include_usage": True}
        done = False
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                item = json.loads(data)
                if item.get("usage"):
                    usage = item["usage"]
                for choice in item["choices"]:
                    content = choice["delta"].get("content")
                    if content:
                        times.append(time.perf_counter() - start)
                        parts.append(content)
                    reason = choice.get("finish_reason") or reason
        assert done
    else:
        response = await client.post("/v1/chat/completions", json=body)
        response.raise_for_status()
        item = response.json()
        choice = item["choices"][0]
        usage = item["usage"]
        reason = choice["finish_reason"]
        parts.append(choice["message"]["content"])
    elapsed = time.perf_counter() - start
    assert usage and usage["completion_tokens"] > 0 and reason and parts
    return {
        "wall": elapsed,
        "first_content": times[0] if times else None,
        "gap_ms": describe([1000 * (b - a) for a, b in itertools.pairwise(times)]),
        "tokens": usage["completion_tokens"],
        "prompt": usage["prompt_tokens"],
        "sha256": hashlib.sha256("".join(parts).encode()).hexdigest(),
        "reason": reason,
    }


async def probe(proc):
    import httpx

    async with httpx.AsyncClient(base_url=URL, timeout=180, trust_env=False) as client:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                if (await client.get("/health", timeout=2)).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("preview endpoint not ready")

        async def wave(name, texts, n, stream):
            start = time.perf_counter()
            rows = await asyncio.gather(
                *(completion(client, t, n, stream) for t in texts)
            )
            wall = time.perf_counter() - start
            print(
                "IQHTTP",
                json.dumps(
                    {
                        "name": name,
                        "stream": stream,
                        "wall": wall,
                        "wall_tps": sum(r["tokens"] for r in rows) / wall,
                        "rows": rows,
                    }
                ),
                flush=True,
            )

        await wave("warm", [CODE], 48, True)
        await wave("coding", [CODE], 768, False)
        await wave("coding-sse", [CODE], 768, True)
        paired = os.getenv("IQR_BALANCED_HTTP") == "1"
        if paired:
            await wave("coding-sse-repeat", [CODE], 768, True)
            await wave("coding-repeat", [CODE], 768, False)
        if os.getenv("IQR_RAM_HTTP"):
            from mix import JOBS

            for c in (8,16):
                await wave(f"agents-c{c}", JOBS[:c],256,True)
                await wave(f"agents-batch-c{c}", JOBS[:c],256,False)
            return
        for c in (4, 8):
            texts = [
                f"Implement a thread-safe C# counter for tenant {i} using ConcurrentDictionary. Give xUnit tests including races. Use class Count{c}."
                for i in range(c)
            ]
            await wave(f"warm-c{c}", texts, 48, True)
            await wave(f"coding-c{c}", texts, 256, True)
            if paired and c == 8:
                await wave("batch-c8", texts, 256, False)
                await wave("batch-c8-repeat", texts, 256, False)
                await wave("coding-c8-repeat", texts, 256, True)


if __name__ == "__main__":
    with subprocess.Popen(
        [sys.executable, "/preview/api_worker.py", *arguments()]
    ) as child:
        try:
            asyncio.run(probe(child))
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(45)
                except subprocess.TimeoutExpired:
                    child.kill()

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import time
import re
from threading import Event, Thread
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

server = "http://127.0.0.1:18746"
model = "qwen4-amd-mxfp4-smoke"
prompt_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 4095
concurrency = int(sys.argv[2]) if len(sys.argv) > 2 else 1
def post(route, body):
    request = Request(server + route, json.dumps(body).encode(), {"Content-Type":"application/json"})
    try:
        return urlopen(request, timeout=120)
    except HTTPError as error:
        raise RuntimeError(f"{route}: HTTP {error.code}: {error.read().decode()}") from error

def storage():
    fields = [int(x) for x in Path("/sys/class/block/nvme1n1/stat").read_text().split()]
    return fields[0], fields[2], fields[3]

def csharp_source(start, count):
    return "\n".join(
        f"public sealed record Message{i}(Guid Id, string Value, DateTimeOffset CreatedAt);"
        for i in range(start, start + count)
    )

nonce = os.getenv("CONTROL_PROMPT_NONCE", "")
prompt = f"{nonce}Review these C# record declarations and propose a generic replacement.\n"
if prompt_tokens <= 32512:
    with post("/tokenize", {"model": model,
                            "prompt": prompt + csharp_source(0, max(400, prompt_tokens // 8))}) as response:
        tokens = json.load(response)["tokens"]
else:
    # The tokenizer route also enforces its context limit. Encode the source in
    # bounded pieces, then send exactly the requested token IDs to completions.
    tokens = []
    for start in range(0, prompt_tokens, 800):
        with post("/tokenize", {"model": model, "add_special_tokens": False,
                                "prompt": (prompt if start == 0 else "\n") + csharp_source(start, 800)}) as response:
            tokens.extend(json.load(response)["tokens"])
        if len(tokens) >= prompt_tokens + 3:
            break
wavesize = max(2, concurrency)
prefixes = []
for index in range(wavesize):
    with post("/tokenize", {"model": model, "add_special_tokens": False,
                            "prompt": f"Independent benchmark request {index + 1}.\n"}) as response:
        prefixes.append(json.load(response)["tokens"])
assert len({tuple(prefix) for prefix in prefixes}) == wavesize

def measure(sample):
    # Vary the first token to prevent an external prefix cache from hiding prefill.
    prefix = prefixes[sample]
    ids = prefix + tokens[:prompt_tokens - len(prefix)]
    assert len(ids) == prompt_tokens
    before = storage()
    start = time.monotonic()
    with post("/v1/completions", {"model":model,"prompt":ids,"stream":True,"temperature":0,
                                 "max_tokens":32,"return_token_ids":True,
                                 **({"cache_salt":os.environ["CONTROL_CACHE_SALT"]} if os.getenv("CONTROL_CACHE_SALT") else {}),
                                 "stream_options":{"include_usage":True}}) as response:
        first = last = None
        output = []
        usage = None
        finish_reason = None
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event["choices"]:
                finish_reason = choice.get("finish_reason") or finish_reason
                generated = choice.get("token_ids") or []
                if generated:
                    last = time.monotonic()
                    if first is None:
                        first = last
                    output.extend(generated)
            usage = event.get("usage") or usage
    after = storage()
    assert first is not None and usage["prompt_tokens"] == len(ids)
    assert finish_reason in {"stop", "length"} and usage["completion_tokens"] == len(output)
    return {"sample":sample,"usage":usage,"ttft_s":first-start,
                      "total_s":last-start,"storage_read_ops":after[0]-before[0],
                      "storage_read_bytes":(after[1]-before[1])*512,
                      "storage_read_ms":after[2]-before[2],"output_token_ids":output,"finish_reason":finish_reason}

stop = Event()
running = []
waiting = []
metric_errors = []

def sample_scheduler():
    while not stop.is_set():
        try:
            with urlopen(server + "/metrics", timeout=3) as response:
                metrics = response.read().decode()
            for key, values in (("running", running), ("waiting", waiting)):
                match = re.search(rf"^vllm:num_requests_{key}\{{[^}}]*\}}\s+(\S+)", metrics, re.MULTILINE)
                if match:
                    values.append(float(match.group(1)))
        except OSError as error:
            metric_errors.append(str(error))
        stop.wait(0.2)

sampler = Thread(target=sample_scheduler, daemon=True)
before = storage()
sampler.start()
wave_start = time.monotonic()
try:
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(measure, range(wavesize)))
    wave_elapsed = time.monotonic() - wave_start
finally:
    stop.set()
    sampler.join(timeout=5)
after = storage()
print(json.dumps({"concurrency": concurrency, "prompt_tokens_per_request": prompt_tokens,
                  "wave_wall_seconds": wave_elapsed,
                  "peak_scheduler_running":max(running, default=None),
                  "peak_scheduler_waiting":max(waiting, default=None), "scheduler_samples":len(running),
                  "sampling_errors":metric_errors, "run_storage_read_ops": after[0] - before[0],
                  "run_storage_read_bytes": (after[1] - before[1]) * 512,
                  "requests": results}), flush=True)

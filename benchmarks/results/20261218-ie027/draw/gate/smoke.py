import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:18746"
name = "qwen4-dev"
evidence = Path(sys.argv[1])

def record(stage, result):
    with evidence.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"stage": stage, "result": result}) + "\n")

def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    return urlopen(Request(base + path, data, {"Content-Type": "application/json"}), timeout=150)

def chat(prompt, **kwargs):
    body = {"model": name, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 96, **kwargs}
    with request("/v1/chat/completions", body) as response:
        return json.load(response)

with request("/health") as response:
    assert response.status == 200
with request("/v1/models") as response:
    models = json.load(response)
record("models", models)
assert any(model["id"] == name and model["max_model_len"] == int(os.getenv("CONTROL_CONTEXT_LEN", "8192")) for model in models["data"])
answer = chat("Answer with the city name only. What is the capital of Japan?",
              chat_template_kwargs={"enable_thinking": False})
record("chat", answer)
assert "tokyo" in answer["choices"][0]["message"]["content"].casefold(), answer
think = chat("Which is larger, 3/7 or 5/11? Show a brief derivation and answer.",
             reasoning_effort="low")
record("reasoning", think)
assert think["choices"][0]["message"].get("reasoning"), think
tool = {"type": "function", "function": {"name": "lookup_city", "description": "Looks up a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
tool_result = chat("Call lookup_city for Tokyo. Use the tool before answering.",
                   tools=[tool], tool_choice="auto", chat_template_kwargs={"enable_thinking": False})
record("tool", tool_result)
call = tool_result["choices"][0]["message"]["tool_calls"][0]["function"]
assert call["name"] == "lookup_city" and json.loads(call["arguments"])["city"].casefold() == "tokyo"
body = {"model": name, "prompt": "Write a detailed explanation of C# generic interfaces.\n",
        "stream": True, "temperature": 0, "min_tokens": 64, "max_tokens": 64,
        "stream_options": {"include_usage": True}}
start = time.monotonic()
first = last = None
usage = None
with request("/v1/completions", body) as response:
    for line in response:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        if any(choice.get("text") for choice in chunk["choices"]):
            last = time.monotonic()
            if first is None:
                first = last
        usage = chunk.get("usage") or usage
record("stream", {"first_s": first, "last_s": last, "usage": usage})
assert first is not None and last > first and usage["completion_tokens"] == 64
print(json.dumps({"models": models, "chat": answer, "reasoning": think, "tool": tool_result,
                  "timing": {"ttft_s": first-start, "decode_s": last-first,
                             "approx_output_tps": 63/(last-first), "usage": usage}}, indent=2))

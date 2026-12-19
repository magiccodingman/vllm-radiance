import json
import urllib.request as u

for i, p in enumerate(
    [
        "Write a C# function to validate a balanced sequence of parentheses. Include tests.",
        "Call get_weather for Seattle.",
        "What is 19 plus 27?",
    ]
):
    d = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": p}],
        "temperature": 0,
        "max_tokens": 1024 if i == 0 else 256,
    }
    if i == 0:
        d["chat_template_kwargs"] = {"enable_thinking": False}
    if i == 1:
        d["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
    with u.urlopen(
        u.Request(
            "http://127.0.0.1:18085/v1/chat/completions",
            json.dumps(d).encode(),
            {"Content-Type": "application/json"},
        ),
        timeout=90,
    ) as f:
        print(f.read().decode().strip(), flush=True)

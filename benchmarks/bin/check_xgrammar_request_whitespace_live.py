"""Replay the synthetic KORMo action through an isolated Radiance endpoint."""
import argparse
import json
import re
from urllib.request import Request, urlopen

EXPECTED = {"action": {"name": "web_fill", "arguments": {"ref": "e12", "text": "Café"}}}
JSON_STRINGS = re.compile(r'"(?:[^"\\]|\\.)*"')


def schema_for(value):
    if not isinstance(value, dict):
        return {"const": value}
    return {
        "type": "object",
        "properties": {key: schema_for(item) for key, item in value.items()},
        "required": list(value),
        "additionalProperties": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="kormo-fp8-mlp")
    args = parser.parse_args()
    schema = schema_for(EXPECTED)
    body = {
        "model": args.model,
        "max_completion_tokens": 192,
        "temperature": 0,
        "seed": 957,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{
            "role": "user",
            "content": "Return the JSON object constrained by the format. Complete it without commentary.",
        }],
    }
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    for compact in (False, True, False, True):
        if compact:
            constraints = {"structured_outputs": {"json": schema, "disable_any_whitespace": True}}
        else:
            constraints = {"response_format": {
                "type": "json_schema",
                "json_schema": {"name": "controlled_probe", "strict": True, "schema": schema},
            }}
        request = Request(
            url, data=json.dumps({**body, **constraints}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=45) as response:
            result = json.load(response)
        choice = result["choices"][0]
        content = choice["message"]["content"] or ""
        print(json.dumps({
            "compact_requested": compact,
            "finish_reason": choice["finish_reason"],
            "completion_tokens": result["usage"]["completion_tokens"],
        }), flush=True)
        if compact:
            if choice["finish_reason"] != "stop" or json.loads(content) != EXPECTED:
                raise SystemExit("Compact request did not return the expected action and stop normally.")
            if any(char in JSON_STRINGS.sub('""', content) for char in "\r\n\t"):
                raise SystemExit("Compact request emitted formatting whitespace.")
        # Flexible output is observational: model generation need not choose
        # whitespace. The CPU matcher checks that it remains legal.


if __name__ == "__main__":
    main()

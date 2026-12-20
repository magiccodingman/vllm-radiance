"""Bounded health and deterministic completion for the local Qwen3.5 surrogate."""

import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


ENDPOINT = "http://127.0.0.1:18746"
MODEL = "a14-qwen35-surrogate"


def main():
    started = time.monotonic()
    while True:
        try:
            with urlopen(ENDPOINT + "/health", timeout=2) as response:
                if response.status == 200:
                    break
        except (URLError, ConnectionError, TimeoutError):
            pass
        if time.monotonic() - started >= 120:
            raise RuntimeError("surrogate startup expired")
        time.sleep(0.25)
    ready = time.monotonic()
    request = Request(
        ENDPOINT + "/v1/completions",
        json.dumps({"model": MODEL, "prompt": "The capital of Japan is",
                    "temperature": 0, "max_tokens": 16, "ignore_eos": True,
                    "return_token_ids": True, "logprobs": 5}).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    choice, = result["choices"]
    if (result["model"] != MODEL or len(choice["token_ids"]) != 16
            or choice["finish_reason"] != "length"):
        raise ValueError("surrogate did not complete its exact-output fixture")
    print(json.dumps({
        "health_wait_s": ready - started,
        "completion_s": time.monotonic() - ready,
        "token_ids": choice["token_ids"],
        "finish_reason": choice["finish_reason"],
        "logprobs": choice["logprobs"],
    }))


if __name__ == "__main__":
    main()

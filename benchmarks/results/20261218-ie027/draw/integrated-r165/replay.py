"""Replay one archived C# request, preserving native IDs in private scratch."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

raw = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(raw).hexdigest() != '347494d09d6e3e3c3f0edd422f4ea76271e1287816f13ae07d3e80b956cc70a3':
    raise ValueError("Unexpected request")
settings = dict(model=os.environ["MODEL_NAME"], temperature=1.0, top_p=.95, top_k=20, min_p=0,
                presence_penalty=0, repetition_penalty=1, seed=3437, max_tokens=8192,
                return_token_ids=True, skip_special_tokens=False, prompt=json.loads(raw))
req = urllib.request.Request("http://127.0.0.1:18746/v1/completions",
                             data=json.dumps(settings).encode(), headers={"Content-Type":"application/json"})
start = time.monotonic()
with urllib.request.urlopen(req, timeout=230) as response:
    result = json.load(response)
result["elapsed"] = time.monotonic() - start
with open(sys.argv[2], "x") as output:
    json.dump(result, output)
if (len(result["choices"]) != 1 or result["usage"]["prompt_tokens"] != 181
        or result["choices"][0]["finish_reason"] == "abort"
        or len(result["choices"][0]["token_ids"]) != result["usage"]["completion_tokens"]):
    raise ValueError("Invalid response")

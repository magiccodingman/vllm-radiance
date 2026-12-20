"""Record top scores from the two pinned drivers without changing the deployed sampler."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
from urllib.request import urlopen

root = Path(__file__).resolve().parent
mode, dest = sys.argv[1:]
dest = Path(dest)
seen = set()


def observe(request, **kwargs):
    if not request.full_url.endswith("/v1/completions"):
        return urlopen(request, **kwargs)
    payload = json.loads(request.data)
    if "logprobs" in payload or "structured_outputs" in payload:
        raise ValueError("Unexpected sampling contract")
    if mode == "raw":
        count = len(payload["prompt"])
        if count not in (8192, 32512):
            raise ValueError("Unexpected raw length")
        payload["logprobs"] = 10
    else:
        if payload["max_tokens"] != 8192 or payload["seed"] != 3437:
            raise ValueError("Unexpected owner request")
        count = 181
        payload.update(max_tokens=3072, logprobs=5)
    if count in seen:
        raise ValueError("Duplicate")
    seen.add(count)
    request.data = json.dumps(payload).encode()
    with urlopen(request, **kwargs) as response:
        raw = response.read()
    result = json.loads(raw)
    choice, = result["choices"]
    if not choice["token_ids"] or len(choice["logprobs"]["top_logprobs"]) != len(choice["token_ids"]):
        raise ValueError("Missing token scores")
    if mode == "raw":
        with (dest / f"raw-{count}.json").open("xb") as f:
            f.write(raw)
    return io.BytesIO(raw)


if mode == "raw":
    path = root / "benchmarks/bin/run_qwen4_retrieval_gate.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "4b4489b4c229770caa097da332d8e2a9fe42b46c93e9a7ab7c545f9d70d9c85b":
        raise ValueError("Changed gate")
    spec = importlib.util.spec_from_file_location("gate", path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.urlopen = observe
    import os
    sys.argv = [str(path), "--base-url", "http://127.0.0.1:18746", "--model", os.environ["MODEL_NAME"],
                "--mode", "plain", "--length", "8192", "32512"]
    status = gate.main()
    if seen != {8192, 32512}:
        raise ValueError("Missing retrieval samples")
    sys.exit(status)
elif mode == "app":
    path = root / "app14.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "fb1b3cd73e7189e5a69344e31eadefab6c1159e8d6db17c78b14cd9b865d945f":
        raise ValueError("Changed replay")
    sys.argv = [str(path), str(root / "prompt-14.json"), str(dest)]
    with patch("urllib.request.urlopen", observe):
        runpy.run_path(str(path), run_name="__main__")
    if seen != {181}:
        raise ValueError("Missing sample")
else:
    raise ValueError(mode)

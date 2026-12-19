"""Compare a saved tool gate prefix to a token-ID capture without exporting text."""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(original, capture, model, count):
    req = read(capture / "request.json")
    if req.pop("return_token_ids") is not True or req != read(original / "request.json"):
        raise ValueError("request changed")
    vocab = model / "tiktoken.model"
    config = model / "tokenizer_config.json"
    words = {}
    for line in vocab.read_bytes().splitlines():
        word, rank = line.split()
        words[int(rank)] = base64.b64decode(word, validate=True)
    for idx, token in read(config)["added_tokens_decoder"].items():
        words[int(idx)] = token["content"].encode()

    rows = []
    for i in range(1, count + 1):
        path = f"raw/{i:03}.json"
        before, after = [read(root / path)["choices"][0] for root in (original, capture)]
        for key in ("finish_reason", "stop_reason"):
            if before[key] != after[key]:
                raise ValueError((i, key))
        for key in ("reasoning", "content"):
            if before["message"][key] != after["message"][key]:
                raise ValueError((i, key))
        old, new = [[c["function"] for c in choice["message"]["tool_calls"]]
                    for choice in (before, after)]
        if old != new or not new:
            raise ValueError((i, "parsed functions changed"))
        ids = after["token_ids"]
        raw = b"".join(words[t] for t in ids)
        names = re.findall(rb"<tool_call>\s*<function=([^>]+)>", raw)
        parsed = [f["name"] for f in new]
        if [s.decode() for s in names] != parsed or raw.count(b"<tool_call>") != len(new):
            raise ValueError((i, "wire mismatch"))
        rows.append(dict(attempt=i, functions=parsed, tokens=len(ids),
                         generated_sha256=hashlib.sha256(raw).hexdigest()))
    return dict(request_sha256=digest(original / "request.json"),
                vocab_sha256=digest(vocab), config_sha256=digest(config), rows=rows)


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:4]), int(sys.argv[4])), indent=2))

"""Compare a saved tool gate prefix to a token-ID capture without exporting text."""
import base64
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(original, capture, model, count):
    req = read(capture / "request.json")
    if count < 1:
        raise ValueError("empty comparison")
    base = read(original / "request.json")
    scores = req.get("logprobs") is True
    if scores:
        if not base.get("return_token_ids") or req != dict(base, logprobs=True, top_logprobs=5):
            raise ValueError("expected matched token capture and top five")
    elif req.pop("return_token_ids") is not True or req != base:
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
        if scores:
            if ids != before["token_ids"]:
                raise ValueError((i, "generated token IDs changed"))
            entries = after["logprobs"]["content"]
            if len(entries) != len(ids):
                raise ValueError((i, "unaligned token scores"))
            prefix = b"<tool_call>\n<function="
            parts = [words[t] for t in ids]
            start = raw.index(prefix) + len(prefix)
            offset = 0
            for pos, part in enumerate(parts):
                if offset == start:
                    break
                offset += len(part)
            if offset != start or part != names[0]:
                raise ValueError((i, "expected single-token first tool name"))
            entry = entries[pos]
            if entry["token"] != parsed[0]:
                raise ValueError((i, "score for a different token"))
            allowed = {t["function"]["name"] for t in base["tools"]}
            values = {t["token"]: t["logprob"] for t in entry["top_logprobs"]
                      if t["token"] in allowed and math.isfinite(t["logprob"])}
            if values.get(parsed[0]) != entry["logprob"]:
                raise ValueError((i, "unverified selected score"))
            rows[-1].update(position=pos, name_logprobs=values)
    return dict(request_sha256=digest(original / "request.json"),
                vocab_sha256=digest(vocab), config_sha256=digest(config), rows=rows)


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:4]), int(sys.argv[4])), indent=2))

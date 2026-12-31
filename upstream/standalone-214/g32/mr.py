import difflib
import json
import os
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

tok = Tokenizer.from_file(
    os.environ["RAD_TOKENIZER_ROOT"]
    + "/Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json"
)
with open("data/mrcr.jsonl") as fp:
    x = list(map(json.loads, fp))
tag = sys.argv[1]
out = Path("data/" + tag + "-mr.jsonl")
done = {r["key"] for r in map(json.loads, out.open())} if out.exists() else set()
with httpx.Client(
    timeout=1000,
    trust_env=False,
    headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
) as c:
    for k in map(int, sys.argv[2:]):
        for n in (8,) if k == 500 else (4, 8):
            candidates = [r for r in x if r["n_needles"] == n]
            if k in (245, 500):
                row = json.loads(
                    Path(f"{n}-{245760 if k == 245 else 500000}.row").read_text()
                )
            else:
                row = min(candidates, key=lambda r: abs(r["n_chars"] - k * 1024 * 3.6))
            key = f"{n}.{row['idx']}"
            if key in done or os.getenv("ONLY_CASE", key) != key:
                continue
            msgs = json.loads(row["prompt"])
            ids = sum(
                len(tok.encode(m["content"], add_special_tokens=False).ids) + 7
                for m in msgs
            )
            print(key, ids, flush=True)
            if ids > (520000 if k == 500 else 258000):
                continue
            body = {
                "model": "muse15",
                "messages": msgs,
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": 2048,
            }
            t = time.time()
            r = c.post("http://127.0.0.1:19883/v1/chat/completions", json=body)
            if not r.is_success:
                raise RuntimeError(r.status_code, r.text[:180])
            j = r.json()
            msg = j["choices"][0]
            ans = msg["message"]["content"] or ""
            pre = row["random_string_to_prepend"]
            ratio = difflib.SequenceMatcher(
                None, ans.removeprefix(pre), row["answer"].removeprefix(pre)
            ).ratio()
            res = {
                "key": key,
                "requested": k,
                "seconds": time.time() - t,
                "usage": j["usage"],
                "timings": j.get("timings"),
                "prefix": ans.startswith(pre),
                "ratio": ratio,
                "same_whitespace_normalized": ans.split() == row["answer"].split(),
                "same_alphanumeric": "".join(filter(str.isalnum, ans))
                == "".join(filter(str.isalnum, row["answer"])),
                "same_numbers": "".join(filter(str.isdigit, ans))
                == "".join(filter(str.isdigit, row["answer"])),
                "same_words": ans.lower().split() == row["answer"].lower().split(),
                "edits": [
                    [op, b - a, e - d, ans[a:b].strip() == row["answer"][d:e].strip()]
                    for op, a, b, d, e in difflib.SequenceMatcher(
                        None, ans, row["answer"], autojunk=False
                    ).get_opcodes()
                    if op != "equal"
                ],
                "score": ratio if ans.startswith(pre) else 0,
                "finish": msg["finish_reason"],
            }
            print(key, res["score"], res["seconds"], res["usage"], flush=True)
            with out.open("a") as fp:
                print(json.dumps(res), file=fp)
            done.add(key)

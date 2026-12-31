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
x = list(map(json.loads, open("data/mrcr.jsonl")))
tag = sys.argv[1]
out = Path("data/" + tag + "-mr.jsonl")
done = {r["key"] for r in map(json.loads, out.open())} if out.exists() else set()
with httpx.Client(
    timeout=1000,
    trust_env=False,
    headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
) as c:
    for k in map(int, sys.argv[2:]):
        for n in (4, 8):
            candidates = [r for r in x if r["n_needles"] == n]
            row = min(candidates, key=lambda r: abs(r["n_chars"] - k * 1024 * 3.6))
            key = f"{n}.{row['idx']}"
            if key in done:
                continue
            msgs = json.loads(row["prompt"])
            ids = sum(
                len(tok.encode(m["content"], add_special_tokens=False).ids) + 7
                for m in msgs
            )
            print(key, ids, flush=True)
            if ids > 258000:
                continue
            body = dict(
                model="muse15",
                messages=msgs,
                temperature=0,
                reasoning_effort="low",
                max_tokens=2048,
            )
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
            res = dict(
                key=key,
                requested=k,
                seconds=time.time() - t,
                usage=j["usage"],
                timings=j.get("timings"),
                prefix=ans.startswith(pre),
                ratio=ratio,
                score=ratio if ans.startswith(pre) else 0,
                finish=msg["finish_reason"],
            )
            print(key, res["score"], res["seconds"], res["usage"], flush=True)
            with out.open("a") as fp:
                print(json.dumps(res), file=fp)
            done.add(key)

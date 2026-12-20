"""Separate instruction-format diagnostic. Never changes the parity verdict."""
import hashlib
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from check_qwen4_mtp_parity import PROMPTS, TRIALS, load
from run_kv_offload_restore_gate import request_json


def format_match(case, text):
    text = text.strip()
    if case == "short_csharp":
        # Sufficient simple declaration only. This is not a C# compiler.
        return bool(re.fullmatch(
            r"(?:public\s+)?sealed\s+record(?:\s+class)?\s+Person\s*"
            r"\(\s*string\s+Name\s*\)\s*;", text))
    if case == "compact_json":
        return text in ('{"ok":true,"count":3}', '{"count":3,"ok":true}')
    if case == "language_neutral":
        return text == "41"
    raise ValueError(case)


def record(case, trial, text, finish, ids):
    return dict(case=case, trial=trial, finish=finish, tokens=len(ids),
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                simple_match=format_match(case, text), preview=text[:80])


def raw(path):
    rows = load(path)
    return [record(k, t, c["text"], c["finish_reason"], c["token_ids"])
            for (k, t), c in rows.items() if isinstance(PROMPTS[k], str)]


def chat():
    for k, prompt in PROMPTS.items():
        if not isinstance(prompt, str):
            continue
        for t in TRIALS:
            body = dict(model="qwen4-dev", messages=[dict(role="user", content=prompt)],
                        temperature=0, seed=20260823, max_tokens=96, return_token_ids=True,
                        chat_template_kwargs=dict(enable_thinking=False), cache_salt=uuid4().hex)
            result = request_json("POST", "http://127.0.0.1:18746/v1/chat/completions", body, timeout=90)
            choice, = result["choices"]
            ids = choice["token_ids"]
            if choice["index"] != 0 or not ids or len(ids) != result["usage"]["completion_tokens"]:
                raise ValueError("invalid choice receipt")
            yield record(k, t, choice["message"]["content"] or "", choice["finish_reason"], ids)


if __name__ == "__main__":
    if sys.argv[1:] == ["chat"]:
        print(json.dumps(list(chat()), indent=2))
    elif len(sys.argv) == 3 and sys.argv[1] == "raw":
        print(json.dumps(raw(Path(sys.argv[2])), indent=2))
    else:
        raise SystemExit("Specify chat or raw FILE")

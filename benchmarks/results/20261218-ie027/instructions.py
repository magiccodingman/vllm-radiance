"""Diagnostic only. Use PYTHONPATH=benchmarks/bin. No owner-suite substitution."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import uuid

from check_qwen4_mtp_parity import PROMPTS, TRIALS
from run_kv_offload_restore_gate import request_json

CASES = {key: value for key, value in PROMPTS.items() if isinstance(value, str)}


def accepted(case, text):
    text = text.strip()
    if case == "language_neutral":
        return text == "41"
    if case == "compact_json":
        return text in ('{"ok":true,"count":3}', '{"count":3,"ok":true}')
    if case == "short_csharp":
        return bool(re.fullmatch(
            r"(?:(?:public|internal)\s+)?sealed\s+record\s+(?:class\s+)?"
            r"Person\s*\(\s*string\s+Name\s*\)\s*(?:;|\{\s*\};?)", text
        ))
    raise ValueError(case)


def capture(path, model):
    with path.open("x") as stream:
        for case, prompt in CASES.items():
            for trial in TRIALS:
                body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                            temperature=0, seed=20260823, max_tokens=96, return_token_ids=True,
                            chat_template_kwargs={"enable_thinking": False}, cache_salt=uuid.uuid4().hex)
                result = request_json("POST", "http://127.0.0.1:18746/v1/chat/completions",
                                      body, timeout=60)
                print(json.dumps(dict(case=case, trial=trial, response=result)), file=stream, flush=True)


def score(path):
    raw = path.read_bytes()
    records = {}
    for line in raw.splitlines():
        row = json.loads(line)
        case = row["case"]
        if case == "original_csharp":
            continue
        choice, = row["response"]["choices"]
        text = choice["text"] if "text" in choice else choice["message"]["content"]
        key = (case, row["trial"])
        if key in records:
            raise ValueError("duplicate")
        records[key] = dict(case=case, trial=row["trial"], finish=choice["finish_reason"],
                            sha256=hashlib.sha256((text or "").encode()).hexdigest(),
                            passed=choice["finish_reason"] == "stop" and accepted(case, text or ""))
    if set(records) != {(case, trial) for case in CASES for trial in TRIALS}:
        raise ValueError("incomplete panel")
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(), results=list(records.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--capture-model")
    args = p.parse_args()
    if args.capture_model:
        capture(args.path, args.capture_model)
    print(json.dumps(score(args.path), indent=2))

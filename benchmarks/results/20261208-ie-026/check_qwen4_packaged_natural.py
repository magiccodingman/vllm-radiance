"""Paired natural-code and reasoning controls for the packaged experimental prefill."""
import json
import re
import statistics
import sys
import time
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18746"
MODEL = "qwen4-fp8-control"
COMPLETION_TOKENS = 32
STREAM_TOKENS = 48
TASKS = {
    "csharp-first-duplicate": (
        "C# coding exercise. Complete the method below with a single statement, no Markdown. "
        "Given an int[] values, return the first input value that appears twice. "
        "Return -1 when there is no duplicate. You may call a helper only if you define it inline. "
        "Static method body:\n", ("HashSet", "Add"),
    ),
    "transaction-retry": (
        "In an append-only consumer, committing a database write and a checkpoint in separate "
        "transactions may cause repeated work after a crash. Name the property the handler should "
        "have so replaying the same event is safe. Answer in one sentence.\nAnswer: ",
        ("idempot",),
    ),
}


def request(route, body):
    return urlopen(Request(BASE+route, data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"}), timeout=100)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def completion(prompt, arm, number, temperature):
    payload = dict(model=MODEL, prompt=prompt, temperature=temperature, top_p=1, seed=125,
                   max_tokens=COMPLETION_TOKENS, ignore_eos=True, logprobs=5, return_token_ids=True,
                   request_id=f"ie026-mhm-{arm}-{number}")
    start = time.monotonic()
    with request("/v1/completions", payload) as reply:
        result = json.load(reply)
    wall = time.monotonic() - start
    row, = result["choices"]
    ids, text, scores = row["token_ids"], row["text"], row["logprobs"]
    if (len(ids) != COMPLETION_TOKENS or row["finish_reason"] != "length"
            or len(scores["token_logprobs"]) != len(ids)):
        raise ValueError("natural completion lacks declared output and scores")
    return dict(ids=ids, text=text, scores=scores, wall_ms=wall*1e3,
                prompt_tokens=result["usage"]["prompt_tokens"])


def stream(prompt, arm, number):
    payload = dict(model=MODEL, prompt=prompt, temperature=0, seed=125, max_tokens=STREAM_TOKENS,
                   ignore_eos=True, stream=True, stream_options={"include_usage": True},
                   request_id=f"ie026-mhm-{arm}-{number}")
    start = time.monotonic()
    first = final = None
    tokens, stop, done = None, None, False
    with request("/v1/completions", payload) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                done = True
                break
            part = json.loads(raw)
            if part.get("usage"):
                tokens = part["usage"]["completion_tokens"]
            for row in part["choices"]:
                if row.get("text"):
                    final = time.monotonic()
                    first = final if first is None else first
                if row.get("finish_reason"):
                    stop = row["finish_reason"]
    if not done or stop != "length" or tokens != STREAM_TOKENS or first is None or final <= first:
        raise ValueError("streaming timing was incomplete")
    return dict(ttft_ms=(first-start)*1e3, output_tps=(tokens-1)/(final-first),
                wall_ms=(time.monotonic()-start)*1e3)


def main(root):
    cases = {}
    serial = 500
    for name, (prompt, terms) in TASKS.items():
        paths = {}
        for temp in (0, 0.6):
            outputs = {"stock": [], "cert": []}
            for arm in ("stock", "cert", "cert", "stock"):
                serial += 1
                outputs[arm].append(completion(prompt, arm, serial, temp))
            a, b = (outputs[arm][0] for arm in ("stock", "cert"))
            if a["prompt_tokens"] != b["prompt_tokens"] or not 1 <= a["prompt_tokens"] <= 512:
                raise ValueError("natural prompt outside the matched prefill contract")
            paths[str(temp)] = {
                "prompt_tokens": a["prompt_tokens"],
                "first_difference": next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True))
                                          if x != y), None),
                "same_scores": a["scores"] == b["scores"],
                "arms": {arm: {
                    "repeat_wire_exact": all(pair[0][key] == pair[1][key] for key in ("ids", "text", "scores")),
                    "output_sha256": digest(pair[0]["ids"]),
                    "score_sha256": digest(pair[0]["scores"]),
                    "keyword_screen": [bool(re.search(re.escape(term), pair[0]["text"], re.I)) for term in terms],
                } for arm, pair in outputs.items()},
            }
        perf = {"stock": [], "cert": []}
        for arm in ("stock", "cert", "cert", "stock"):
            serial += 1
            perf[arm].append(stream(prompt, arm, serial))
        cases[name] = {"temperature_controls": paths, "stream_runs": perf,
                       "stream_median": {arm: {metric: statistics.median(row[metric] for row in runs)
                                                for metric in runs[0]} for arm, runs in perf.items()}}
    with (root/"natural-panel.json").open("x") as out:
        json.dump(cases, out, indent=2, allow_nan=False)
    print("paired natural serving panel completed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Retain matched stock and native-MTP greedy wire evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18746"
FIXTURES = (
    "In C#, show how to cancel an async operation with a CancellationToken.",
    "Continue the numeric pattern: 2, 3, 5, 8, 13, 21,",
    "Give a short explanation of what database transaction isolation prevents.",
)
STATS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)


def metric_counts():
    with urlopen(BASE + "/metrics", timeout=10) as response:
        raw = response.read().decode()
    result = {}
    for name in STATS:
        samples = [float(line.split()[-1]) for line in raw.splitlines()
                   if line.startswith(name + "{") or line.startswith(name + " ")]
        result[name] = int(sum(samples))
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def complete(prompt):
    payload = dict(model="qwen38-ie026", prompt=prompt, temperature=0, seed=17,
                   max_tokens=48, ignore_eos=True, return_token_ids=True,
                   return_tokens_as_token_ids=True, logprobs=5)
    req = Request(BASE + "/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        obj = json.load(response)
    choice, = obj["choices"]
    if len(choice["token_ids"]) != 48 or choice["finish_reason"] != "length":
        raise ValueError("unexpected output shape or termination")
    logs = choice["logprobs"]
    if len(logs["top_logprobs"]) != 48 or len(logs["token_logprobs"]) != 48:
        raise ValueError("incomplete aligned logprob evidence")
    result = dict(ids=digest(choice["token_ids"]), text=digest(choice["text"]),
                  finish_reason=choice["finish_reason"], output_tokens=48,
                  logprobs_sha256=digest(logs))
    return result, dict(ids=choice["token_ids"], top=logs["top_logprobs"], chosen=logs["token_logprobs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "mtp"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before = metric_counts()
    cases = {}
    private = {}
    for prompt in FIXTURES:
        first, first_trace = complete(prompt)
        repeat, repeat_trace = complete(prompt)
        key = digest(prompt)
        cases[key] = dict(result=first, repeat=repeat, repeat_exact=first == repeat)
        private[key] = dict(initial=first_trace, repeat=repeat_trace)
    after = metric_counts()
    delta = {name: after[name] - before[name] for name in STATS}
    result = dict(mode=args.mode, metrics=delta, cases=cases)
    raw = args.output.with_suffix(".private.json")
    with os.fdopen(os.open(raw, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(private, stream)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    if args.mode == "mtp" and (
        delta[STATS[0]] <= 0 or delta[STATS[1]] <= 0 or delta[STATS[2]] <= 0
    ):
        raise SystemExit("MTP metrics did not prove drafting and acceptance")


if __name__ == "__main__":
    main()

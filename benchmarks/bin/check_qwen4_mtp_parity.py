#!/usr/bin/env python3
"""Capture and compare the Qwen4 greedy MTP regression witnesses."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .run_kv_offload_restore_gate import cached_tokens, request_json
else:
    from run_kv_offload_restore_gate import cached_tokens, request_json


PROMPTS = {
    "original_csharp": [7734, 264, 11346, 15673, 314, 351, 2, 13553, 23344, 13, 198],
    "short_csharp": "Return only valid C# code for a sealed record Person with one string Name parameter.\n",
    "compact_json": 'Return only compact JSON with the field "ok" set to true and "count" set to 3.\n',
    "language_neutral": "What is 24 plus 17? Answer with the number only.\n",
}
TRIALS = range(3)


def capture(args):
    salt = uuid4().hex
    with args.output.open("x") as receipt:
        for case, prompt in PROMPTS.items():
            for trial in TRIALS:
                body = dict(model=args.model, prompt=prompt, temperature=0, seed=20260823,
                            max_tokens=96, logprobs=5, return_token_ids=True,
                            cache_salt=f"{salt}-{case}-{trial}")
                result = request_json("POST", f"{args.base_url.rstrip('/')}/completions", body, timeout=100)
                print(json.dumps(dict(case=case, trial=trial, response=result)), file=receipt, flush=True)
    load(args.output)


def load(path):
    return parse(path, path.read_bytes())


def parse(path, data):
    rows = {}
    expected = {(case, trial) for case in PROMPTS for trial in TRIALS}
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        key = row["case"], row["trial"]
        if key in rows or key not in expected:
            raise ValueError(f"{path}: unexpected or duplicate case {key}")
        response = row["response"]
        choice, = response["choices"]
        for field in ("prompt_token_ids", "token_ids"):
            ids = choice[field]
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError(f"{path}: missing valid {field} for {key}")
        usage = response["usage"]
        if (cached_tokens(response)
                or usage["prompt_tokens"] != len(choice["prompt_token_ids"])
                or usage["completion_tokens"] != len(choice["token_ids"])
                or choice["finish_reason"] not in ("stop", "length")
                or not isinstance(choice["text"], str)):
            raise ValueError(f"{path}: invalid completion evidence for {key}")
        rows[key] = choice
    if rows.keys() != expected:
        raise ValueError(f"{path}: missing cases {sorted(expected - rows.keys())}")
    return rows


def comparison(reference, candidate):
    differences = []
    for key, left in reference.items():
        right = candidate[key]
        fields = [name for name in ("prompt_token_ids", "token_ids", "text", "finish_reason")
                  if left[name] != right[name]]
        if fields:
            differences.append(dict(case=key[0], trial=key[1], fields=fields))
    return dict(compared=len(reference), matched=len(reference)-len(differences),
                differences=differences)


def compare(args):
    result = comparison(load(args.reference), load(args.candidate))
    with args.output.open("x") as report:
        json.dump(result, report, indent=2)
        report.write("\n")
    return int(bool(result["differences"]))


# Owner-approved IE-027 R119. Keep ordinary MTP comparisons independent.
PINS = {
    "dec05": "124884bd039e758cc27094619e83c0fbfb464e11d67a7c0f8bf6dc4fe60176c7",
    "dec09_direct": "8eb230b9339218713bc12a18ec5ae7b4f24c02fbebcff9507abba0e5387e97b1",
    "dec09_draft": "75323e1458bee484a264a122fb7b132bf355a24462d3fbaefba22e52ca8958d5",
}


def history(args):
    sources, hashes = {}, {}
    for name in (*PINS, "candidate"):
        path = getattr(args, name)
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if name in PINS and hashes[name] != PINS[name]:
            raise ValueError(f"Historical receipt mismatch: {name}")
        sources[name] = parse(path, data)
    binding = "dec05" if args.profile == "stock" else "dec09_" + args.mode
    results = {name: comparison(sources[name], sources["candidate"]) for name in PINS}
    passed = not results[binding]["differences"]
    with args.output.open("x") as report:
        json.dump(dict(profile=args.profile, mode=args.mode, binding=binding,
                       passed=passed, sha256=hashes, comparisons=results), report, indent=2)
        report.write("\n")
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--base-url", required=True, help="Endpoint including /v1")
    collect.add_argument("--model", required=True)
    collect.add_argument("--output", required=True, type=Path)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--output", required=True, type=Path)
    historical = commands.add_parser("history", help="IE-027 only. Declare the measured profile before comparison.")
    historical.add_argument("--profile", choices=("stock", "invariant"), required=True)
    historical.add_argument("--mode", choices=("direct", "draft"), required=True)
    for name in (*PINS, "candidate", "output"):
        historical.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    if args.command == "history":
        return history(args)
    return capture(args) if args.command == "capture" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())

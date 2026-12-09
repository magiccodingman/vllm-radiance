#!/usr/bin/env python3
"""Require exact greedy continuation after a hybrid prefix hit and multi-block suffix."""

import argparse
import json
import re
import urllib.request
import uuid
from pathlib import Path

from run_kv_offload_restore_gate import cached_tokens, request_json


PROMPTS = (
    "The archive lists a cedar tree, a blue heron, and a small stone bridge. ",
    "A technician measured twelve volts at the input and five volts at the output. ",
    "The meeting begins at nine, with a short break before the final report. ",
)


def iteration_buckets(base_url, thresholds):
    samples = dict.fromkeys(thresholds, 0)
    found = set()
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as response:
        for line in response.read().decode().splitlines():
            if not line.startswith("vllm:iteration_tokens_total_bucket{"):
                continue
            match = re.search(r'\ble="([^"]+)"', line)
            if match and float(match[1]) in samples:
                threshold = float(match[1])
                samples[threshold] += int(float(line.split()[-1]))
                found.add(threshold)
    if found != samples.keys():
        raise ValueError(f"configure the iteration_tokens histogram with buckets {thresholds[:-1]}")
    return samples


def tokenize_fixture(post, sentence, required):
    repetitions = min(32, required)
    tokens = post("/tokenize", {"prompt": sentence * repetitions, "add_special_tokens": False})["tokens"]
    if not tokens:
        raise ValueError("fixture tokenization returned no tokens")
    if len(tokens) < required:
        # Estimate a bounded second request from the measured token density.
        repetitions = (required * repetitions + len(tokens) - 1) // len(tokens) + 2
        tokens = post("/tokenize", {"prompt": sentence * repetitions, "add_special_tokens": False})["tokens"]
    if len(tokens) < required:
        raise ValueError("fixture tokenization did not cover the requested geometry")
    return tokens[:required]


def run_case(base_url, model, sentence, block_tokens, prefill_budget, iteration_cutoff=None):
    base_url = base_url.rstrip("/").removesuffix("/v1")
    def post(path, payload):
        return request_json("POST", f"{base_url}{path}", {"model": model, **payload}, timeout=180)

    prefix = 2 * block_tokens
    suffix = 2 * block_tokens + 11
    prompt = tokenize_fixture(post, sentence, prefix + suffix)

    def completion(token_ids, salt, max_tokens):
        response = post("/v1/completions", {
            "prompt": token_ids,
            "cache_salt": salt,
            "temperature": 0,
            "seed": 17,
            "max_tokens": max_tokens,
            "return_token_ids": True,
        })
        choice = response["choices"][0]
        usage = response["usage"]
        cache_details = usage.get("prompt_tokens_details") or {}
        return {
            "cached": cached_tokens(response),
            "cache_telemetry_present": cache_details.get("cached_tokens") is not None,
            "prompt_tokens": usage["prompt_tokens"],
            "token_ids": choice["token_ids"],
            "text": choice["text"],
            "finish_reason": choice["finish_reason"],
        }

    resume_salt = uuid.uuid4().hex
    cold = completion(prompt, uuid.uuid4().hex, 32)
    primer = completion(prompt[: prefix + 1], resume_salt, 1)
    cutoff = 2 * block_tokens - 1 if iteration_cutoff is None else iteration_cutoff
    if not 2 * block_tokens - 1 <= cutoff < suffix:
        raise ValueError("the iteration cutoff must prove a multi-block step and admit the suffix")
    thresholds = (cutoff, prefill_budget, float("inf"))
    before = iteration_buckets(base_url, thresholds)
    resumed = completion(prompt, resume_salt, 32)
    after = iteration_buckets(base_url, thresholds)
    deltas = {key: after[key] - before[key] for key in thresholds}
    multi_block_steps = deltas[prefill_budget] - deltas[cutoff]
    oversized_steps = deltas[float("inf")] - deltas[prefill_budget]
    passed = (
        multi_block_steps == 1
        and oversized_steps == 0
        and cold["cached"] == primer["cached"] == 0
        and resumed["cached"] == prefix
        and cold["prompt_tokens"] == resumed["prompt_tokens"] == len(prompt)
        and primer["prompt_tokens"] == prefix + 1
        and len(primer["token_ids"] or ()) == 1
        and bool(cold["token_ids"])
        and all(cold[key] == resumed[key] for key in ("token_ids", "text", "finish_reason"))
    )
    return {
        "cold": cold, "primer": primer, "resumed": resumed,
        "multi_block_steps": multi_block_steps, "oversized_steps": oversized_steps,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-block-tokens", type=int, required=True)
    parser.add_argument("--prefill-budget", type=int, required=True)
    parser.add_argument("--iteration-cutoff", type=int,
                        help="use an installed histogram bucket between 2*block-1 and 2*block+10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    block = args.cache_block_tokens
    if block < 16 or args.prefill_budget < 2 * block + 11:
        parser.error("the prefill budget must admit at least two cache blocks plus an unaligned tail")
    if args.output.exists():
        parser.error(f"result already exists: {args.output}")

    cases = [
        run_case(args.base_url, args.model, sentence, block, args.prefill_budget, args.iteration_cutoff)
        for sentence in PROMPTS
    ]
    result = {
        "model": args.model,
        "cache_block_tokens": block,
        "prefill_budget": args.prefill_budget,
        "iteration_cutoff": args.iteration_cutoff if args.iteration_cutoff is not None else 2 * block - 1,
        "cases": cases,
        "passed": all(case["passed"] for case in cases),
    }
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({"passed": result["passed"], "cases": len(cases)}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

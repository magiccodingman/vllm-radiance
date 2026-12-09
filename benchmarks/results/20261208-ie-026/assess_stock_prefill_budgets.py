#!/usr/bin/env python3
"""Compare repeatability and cross-budget score changes for matched stock prompts."""

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

LENGTHS = (64, 2016, 2056, 2164)
SAMPLES = 3
OUTPUT_TOKENS = 32


def comparisons(pairs):
    results = []
    for left, right in pairs:
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            raise ValueError("prompt token fingerprints differ")
        scores = [row["logprobs"]["token_logprobs"] for row in (left, right)]
        if any(len(x) != OUTPUT_TOKENS for x in scores):
            raise ValueError("incomplete score evidence")
        delta = [abs(a - b) for a, b in zip(*scores)]
        nonzero = [i for i, value in enumerate(delta) if value != 0]
        results.append({
            "exact_tokens": left["token_ids"] == right["token_ids"],
            "exact_text": left["text"] == right["text"],
            "exact_finish": left["finish_reason"] == right["finish_reason"],
            "changed_selected": len(nonzero),
            "first_selected": nonzero[0] if nonzero else None,
            "max_abs": max(delta),
            "exact_top": left["logprobs"]["top_logprobs"] == right["logprobs"]["top_logprobs"],
        })
    return results


def load_arm(root, length):
    blobs = [(root / f"{length}-{i}.json").read_bytes() for i in range(SAMPLES)]
    rows = list(map(json.loads, blobs))
    for row in rows:
        if len(row["prompt_token_ids"]) != length or len(row["token_ids"]) != OUTPUT_TOKENS:
            raise ValueError("unexpected prompt or output extent")
    return rows, [hashlib.sha256(blob).hexdigest() for blob in blobs]


def assess(low, high):
    report = {}
    for length in LENGTHS:
        a, a_hashes = load_arm(low, length)
        b, b_hashes = load_arm(high, length)
        report[length] = {
            "within_2048": comparisons(combinations(a, 2)),
            "within_4096": comparisons(combinations(b, 2)),
            "cross_budget": comparisons(product(a, b)),
            "wire_sha256_2048": a_hashes,
            "wire_sha256_4096": b_hashes,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget_2048", type=Path)
    parser.add_argument("budget_4096", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.budget_2048, args.budget_4096), indent=2))


if __name__ == "__main__":
    main()

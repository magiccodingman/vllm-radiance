#!/usr/bin/env python3
"""Compare repeatability and cross-budget score changes for matched stock prompts."""

import argparse
import hashlib
from itertools import combinations, product
import math
import json
from pathlib import Path

LENGTHS = (64, 2016, 2056, 2164)
SAMPLES = 3
OUTPUT_TOKENS = 32


def validate_score_panel(row):
    scores = row["logprobs"]["token_logprobs"]
    top = row["logprobs"]["top_logprobs"]
    if any(len(values) != OUTPUT_TOKENS for values in (row["token_ids"], scores, top)):
        raise ValueError("incomplete token or score evidence")
    if any(not isinstance(entry, dict) or not entry for entry in top):
        raise ValueError("missing top-logprob evidence")
    values = [*scores, *(value for entry in top for value in entry.values())]
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("invalid logprob in wire evidence")


def comparisons(pairs):
    results = []
    for left, right in pairs:
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            raise ValueError("prompt token fingerprints differ")
        for row in (left, right):
            validate_score_panel(row)
        scores = [row["logprobs"]["token_logprobs"] for row in (left, right)]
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


def assess_grouped(solo, grouped):
    arms = {}
    fingerprints = {}
    for label, folder, roles in (
        ("solo", solo, {"focal"}),
        ("grouped", grouped, {"focal", "peer"}),
    ):
        arms[label] = []
        for sample in range(SAMPLES):
            data = (folder / f"{sample}.json").read_bytes()
            payload = json.loads(data)
            if set(payload) != roles:
                raise ValueError(f"unexpected request roles in {label} sample {sample}")
            for role, row in payload.items():
                if len(row["prompt_token_ids"]) != (2164 if role == "focal" else 128):
                    raise ValueError(f"unexpected prompt extent for {label} {role}")
                if len(row["token_ids"]) != OUTPUT_TOKENS:
                    raise ValueError(f"unexpected output extent for {label} {role}")
            arms[label].append(payload)
            fingerprints[f"{label}/{sample}"] = hashlib.sha256(data).hexdigest()
    focal_solo = [sample["focal"] for sample in arms["solo"]]
    focal_grouped = [sample["focal"] for sample in arms["grouped"]]
    peer = [sample["peer"] for sample in arms["grouped"]]
    return {
        "within_solo_focal": comparisons(combinations(focal_solo, 2)),
        "within_grouped_focal": comparisons(combinations(focal_grouped, 2)),
        "within_grouped_peer": comparisons(combinations(peer, 2)),
        "solo_vs_grouped_focal": comparisons(product(focal_solo, focal_grouped)),
        "wire_sha256": fingerprints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget_2048", type=Path)
    parser.add_argument("budget_4096", type=Path)
    parser.add_argument("--grouped", action="store_true", help="Compare solo and grouped request captures")
    args = parser.parse_args()
    method = assess_grouped if args.grouped else assess
    print(json.dumps(method(args.budget_2048, args.budget_4096), indent=2))


if __name__ == "__main__":
    main()

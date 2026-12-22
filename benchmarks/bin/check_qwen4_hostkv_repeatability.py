"""Compare paired device-cache and host-cache restore witnesses."""

import argparse
from itertools import combinations, zip_longest
import json
from pathlib import Path


ARMS = ("device-a", "device-b", "host-a", "host-b")


def first_difference(left, right):
    for position, (a, b) in enumerate(zip_longest(left, right)):
        if a != b:
            return {"position": position, "left": a, "right": b}
    return None


def compare_arms(arms):
    comparisons = []
    for left, right in combinations(arms, 2):
        witnesses = []
        for a, b in zip(arms[left]["outputs"], arms[right]["outputs"], strict=True):
            delta = first_difference(a["ids"], b["ids"])
            if delta is not None:
                position = delta["position"]
                for side, row in (("left", a), ("right", b)):
                    scores = (row.get("logprobs") or {}).get("top_logprobs") or []
                    delta[f"{side}_top_logprobs"] = scores[position] if position < len(scores) else None
            witnesses.append({
                "exact": delta is None and a["finish"] == b["finish"] and a["text"] == b["text"],
                "first_token_difference": delta,
            })
        comparisons.append({"left": left, "right": right, "witnesses": witnesses})
    return comparisons


def analyze(waves, *, connector_disabled=False, device_pair_only=False):
    expected_arms = ARMS
    if connector_disabled:
        expected_arms = ("device-a", "device-b", "cold")
    if device_pair_only:
        expected_arms = ("device-a", "device-b")
    repeats = {}
    for wave in waves:
        repeat = repeats.setdefault(wave["repeat"], {})
        arm = wave["arm"]
        if arm not in expected_arms or arm in repeat:
            raise ValueError(f"Unexpected or duplicate arm {arm} in repeat {wave['repeat']}")
        repeat[arm] = wave
    if not repeats:
        raise ValueError("No replay waves")

    results = []
    for index, arms in sorted(repeats.items()):
        if arms.keys() != set(expected_arms):
            raise ValueError(f"Incomplete replay repeat {index}")
        reference = arms["device-a"]
        cached = [row["cached"] for row in reference["outputs"]]
        valid = len(cached) == 2 and all(value > 0 for value in cached)
        for name, arm in arms.items():
            host = name.startswith("host")
            expected_cached = [0, 0] if name == "cold" else cached
            valid &= (
                len(arm["outputs"]) == 2
                and all(row["ids"] and isinstance(row["text"], str) and row["finish"]
                        for row in arm["outputs"])
                and arm["peak_request_count"] == 2
                and not arm["sample_errors"]
                and arm["preemptions"] == 0
                and arm["primer_ids"] == reference["primer_ids"]
                and [row["cached"] for row in arm["outputs"]] == expected_cached
                and arm["external_hits"] == (sum(cached) if host else 0)
                and (arm["load_bytes"] > 0 if host else arm["load_bytes"] == 0)
            )
        comparisons = compare_arms(arms)
        results.append({"repeat": index, "valid_controls": bool(valid), "comparisons": comparisons})
    return results


def compare_receipts(reference, candidate):
    """Compare runs only after independently verifying their restore controls."""
    reference, candidate = list(reference), list(candidate)
    controls = [
        {row["repeat"]: row["valid_controls"] for row in analyze(waves)}
        for waves in (reference, candidate)
    ]
    indexed = [
        {(row["repeat"], row["arm"]): row for row in waves}
        for waves in (reference, candidate)
    ]
    if indexed[0].keys() != indexed[1].keys():
        raise ValueError("Replay receipts have different repeat or arm coverage")
    results = []
    for repeat in sorted(controls[0]):
        valid = controls[0][repeat] and controls[1][repeat]
        comparisons = []
        for arm in ARMS:
            left, right = (waves[repeat, arm] for waves in indexed)
            valid &= (
                left["primer_ids"] == right["primer_ids"]
                and left.get("arrival_first_index") == right.get("arrival_first_index")
                and left.get("arrival_gap_ms") == right.get("arrival_gap_ms")
                and [row["cached"] for row in left["outputs"]] == [
                    row["cached"] for row in right["outputs"]
                ]
            )
            comparison, = compare_arms({"reference": left, "candidate": right})
            comparisons.append({"arm": arm, **comparison})
        results.append({"repeat": repeat, "valid_controls": bool(valid), "comparisons": comparisons})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--connector-disabled", action="store_true")
    modes.add_argument("--device-pair-only", action="store_true",
                       help="Analyze two device-warm arms as a scheduling diagnostic")
    parser.add_argument("--compare-to", type=Path, help="Compare against a candidate receipt")
    args = parser.parse_args()
    waves = (json.loads(line) for line in args.receipt.read_text().splitlines())
    if args.compare_to:
        if args.connector_disabled or args.device_pair_only:
            parser.error("--compare-to requires both device and host arms")
        candidate = (json.loads(line) for line in args.compare_to.read_text().splitlines())
        results = compare_receipts(waves, candidate)
    else:
        results = analyze(waves, connector_disabled=args.connector_disabled,
                          device_pair_only=args.device_pair_only)
    print(json.dumps(results, indent=2))
    return int(not all(
        repeat["valid_controls"] and all(
            witness["exact"] for pair in repeat["comparisons"] for witness in pair["witnesses"]
        ) for repeat in results
    ))


if __name__ == "__main__":
    raise SystemExit(main())

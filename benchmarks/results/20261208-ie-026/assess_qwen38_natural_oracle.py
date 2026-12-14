"""Compare serial greedy target traces with saved native MTP arms."""

import argparse
import json
from pathlib import Path

from qwen38_mtp_wire_capture import STATS, digest


def read(path):
    return json.loads(path.read_bytes())


def load_arm(root, name, *, speculative):
    wire = read(root / f"{name}.json")
    traces = read(root / f"{name}.private.json")
    if wire["cases"].keys() != traces.keys():
        raise ValueError(f"{name}: wire and trace fixtures differ")
    metrics = wire["metrics"]
    if any((metrics[key] <= 0 if speculative else metrics[key] != 0)
           for key in STATS):
        raise ValueError(f"{name}: invalid speculative counters")
    for key, pair in traces.items():
        case = wire["cases"][key]
        if any(case[field]["ids"] != digest(pair[trace]["ids"])
               for field, trace in (("result", "initial"), ("repeat", "repeat"))):
            raise ValueError(f"{name}: wire did not authenticate token trace for {key}")
        if not case["repeat_exact"] or pair["initial"] != pair["repeat"]:
            raise ValueError(f"{name}: non-repeatable fixture {key}")
    return metrics, {key: pair["initial"] for key, pair in traces.items()}


def first_difference(left, right):
    return next((index for index, pair in enumerate(zip(left, right, strict=True))
                 if pair[0] != pair[1]), None)


def compare(oracle, arm):
    expected, observed = oracle["ids"], arm["ids"]
    first = first_difference(expected, observed)
    if {len(trace[key]) for trace in (oracle, arm) for key in ("ids", "top", "chosen")} != {48}:
        raise ValueError("unexpected aligned trace length")
    shared = len(expected) if first is None else first
    # At the differing token the preceding context still agrees. Later
    # logprobs condition on different histories and cannot measure parity.
    comparable = len(expected) if first is None else first + 1
    return {
        "first_token_difference": first,
        "common_prefix_tokens": shared,
        "first_top_logprobs_difference_on_common_history": first_difference(
            oracle["top"][:comparable], arm["top"][:comparable]
        ),
        "max_chosen_logprob_delta_on_common_tokens": max(
            (abs(a - b) for a, b in zip(oracle["chosen"][:shared], arm["chosen"][:shared], strict=True)),
            default=None,
        ),
    }


def grade(oracle_root, mtp_root):
    for root in (oracle_root, mtp_root):
        if (root / "exit-status.txt").read_text().strip() != "0" or (root / "watchdog-stop").exists():
            raise ValueError(f"guarded run did not complete: {root.name}")
        stream = read(root / "restored-stream.json")
        if not stream["done"] or stream["finish_events"] != 1 or stream["content_chunks"] <= 0:
            raise ValueError(f"endpoint restoration failed: {root.name}")
    serial_metrics, oracle = load_arm(oracle_root, "control", speculative=False)
    result = {"runs": [oracle_root.name, mtp_root.name], "serial_metrics": serial_metrics, "arms": {}}
    for label, filename in (("stock_mtp", "control"), ("paged_mtp", "mtp")):
        metrics, arm = load_arm(mtp_root, filename, speculative=True)
        if oracle.keys() != arm.keys():
            raise ValueError(f"{label}: oracle fixture mismatch")
        result["arms"][label] = {
            "metrics": metrics,
            "cases": {key: compare(oracle[key], arm[key]) for key in oracle},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle_root", type=Path)
    parser.add_argument("mtp_root", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

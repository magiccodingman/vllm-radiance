"""Bracket the single marked held-out decoder trace with frozen stock wires."""

import argparse
import json
from pathlib import Path

from check_qwen38_mtp_forced_prefix import completion, metric_delta, post
from qwen38_mtp_wire_capture import FIXTURES, digest, metric_counts


def run(mode, output, archive, reference, intervention=False, verifier_intervention=False):
    if intervention and mode != "control":
        raise ValueError("convolution intervention requires a serial arm")
    if verifier_intervention and mode != "mtp":
        raise ValueError("normalization intervention requires a verifier arm")
    intervention = intervention or verifier_intervention
    prompt = FIXTURES[2]
    key = digest(prompt)
    receipt = json.loads(reference.read_bytes())
    (arm,) = (arm for arm in receipt["arms"] if arm["mode"] == mode)
    if arm["fixture"] != key:
        raise ValueError("reference fixture changed")
    archived = json.loads((archive / f"{mode}.private.json").read_bytes())[key]["initial"]
    tokens = post("/tokenize", {"model": "qwen38-ie026", "prompt": prompt,
                              "add_special_tokens": False})["tokens"]
    prefix = tokens + archived["ids"][:1]
    expected = arm["cases"]["1/4"]
    if digest(prefix) != expected["prefix"]:
        raise ValueError("held-out prefix changed")
    spans = []
    with output.open("x", buffering=1) as sink:
        for index, marker in enumerate((None, "ie026-native-verifier", None)):
            before = metric_counts()
            actual = completion(prefix, 4, marker)
            delta = metric_delta(before, metric_counts())
            same_wire = (digest(actual["ids"]) == expected["ids"]
                         and digest(actual["scores"]) == expected["scores"]
                         and [digest(row) for row in actual["scores"]] == expected["score_rows"])
            if any(delta != counters for counters in expected["request_metrics"]):
                raise ValueError("held-out request counters changed")
            if intervention and marker is not None:
                if actual["ids"][0] != archived["ids"][1] or digest(actual["scores"][0]) != expected["score_rows"][0]:
                    raise ValueError("intervention changed the unmodified initial output")
            elif not same_wire:
                row_digests = [digest(row) for row in actual["scores"]]
                first_difference = next((i for i, (actual_row, expected_row) in enumerate(
                    zip(row_digests, expected["score_rows"])) if actual_row != expected_row), None)
                raise ValueError(
                    f"held-out observer changed frozen {mode} arm {index}: "
                    f"ids_match={digest(actual['ids']) == expected['ids']}, "
                    f"scores_match={digest(actual['scores']) == expected['scores']}, "
                    f"score_row_count={len(row_digests)}, "
                    f"expected_score_row_count={len(expected['score_rows'])}, "
                    f"first_differing_score_row={first_difference}"
                )
            arm_receipt = {"marked": marker is not None, "metrics": delta}
            if intervention:
                arm_receipt["matches_stock_wire"] = same_wire
            spans.append(arm_receipt)
        json.dump({"mode": mode, "fixture": key, "prefix_tokens": len(prefix),
                   "prefix_digest": expected["prefix"], "initial_position": len(prefix) - 1,
                   "frozen_wire": not intervention, "arms": spans}, sink, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "mtp"))
    for name in ("output", "archive", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--intervention", action="store_true")
    parser.add_argument("--verifier-intervention", action="store_true")
    run(**vars(parser.parse_args()))

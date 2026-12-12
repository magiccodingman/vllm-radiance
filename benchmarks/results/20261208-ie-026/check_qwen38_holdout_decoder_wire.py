"""Bracket the single marked held-out decoder trace with frozen stock wires."""

import argparse
import json
from pathlib import Path

from check_qwen38_mtp_forced_prefix import completion, metric_delta, post
from qwen38_mtp_wire_capture import FIXTURES, digest, metric_counts


def run(mode, output, archive, reference):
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
        for marker in (None, "ie026-native-verifier", None):
            before = metric_counts()
            actual = completion(prefix, 4, marker)
            delta = metric_delta(before, metric_counts())
            if (digest(actual["ids"]) != expected["ids"]
                    or digest(actual["scores"]) != expected["scores"]
                    or [digest(row) for row in actual["scores"]] != expected["score_rows"]
                    or any(delta != counters for counters in expected["request_metrics"])):
                raise ValueError("held-out observer changed the frozen request")
            spans.append({"marked": marker is not None, "metrics": delta})
        json.dump({"mode": mode, "fixture": key, "prefix_tokens": len(prefix),
                   "prefix_digest": expected["prefix"], "initial_position": len(prefix) - 1,
                   "frozen_wire": True, "arms": spans}, sink, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "mtp"))
    for name in ("output", "archive", "reference"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

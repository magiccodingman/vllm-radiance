"""Probe the held-out transaction-isolation history using the pinned stock arms."""

import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_rows import compare_scored_panel
from check_qwen38_mtp_forced_prefix import completion, metric_delta, post
from qwen38_mtp_wire_capture import FIXTURES, STATS, complete, digest, metric_counts


GEOMETRIES = ((1, 1), (1, 4), (24, 4))


def measured_completion(prefix, width, request_id=None):
    before = metric_counts()
    response = completion(prefix, width, request_id)
    return response, metric_delta(before, metric_counts())


def run(mode, output, archive, position_scores=False, candidate_reference=None,
        marked_window=None):
    prompt = FIXTURES[2]
    key = digest(prompt)
    archived = {}
    for arm in ("control", "mtp"):
        record = json.loads((archive / f"{arm}.private.json").read_bytes())[key]
        if record["initial"] != record["repeat"]:
            raise ValueError(f"unrepeatable archived {arm} wire")
        archived[arm] = record["initial"]
    serial, verifier = archived["control"], archived["mtp"]
    if serial["ids"] != verifier["ids"] or serial["top"][1] == verifier["top"][1]:
        raise ValueError("held-out score-only witness changed")

    if marked_window not in (None, "1/4"):
        raise ValueError("unsupported marked observer window")
    if marked_window is not None and candidate_reference is None:
        raise ValueError("marked window requires a candidate reference")
    target = None
    if candidate_reference is not None:
        if mode != "mtp" or not position_scores:
            raise ValueError("candidate comparison requires the scored MTP arm")
        receipt = json.loads(candidate_reference.read_bytes())
        (target,) = (arm for arm in receipt["arms"] if arm["mode"] == "control")
        if target["fixture"] != key or not target["natural_exact"]:
            raise ValueError("candidate target reference is not the frozen held-out arm")
        inventory = {f"{offset}/{width}" for offset, width in GEOMETRIES}
        if set(target["cases"]) != inventory:
            raise ValueError("candidate target reference has an incomplete panel")

    before = metric_counts()
    _, natural = complete(prompt)
    natural_exact = natural == archived[mode]
    if not natural_exact and target is None:
        raise ValueError(f"held-out {mode} natural wire changed")
    natural_delta = metric_delta(before, metric_counts())
    if any((natural_delta[name] > 0) != (mode == "mtp") for name in STATS):
        raise ValueError(f"unexpected {mode} native speculation metrics")
    prompt_ids = post("/tokenize", {"model": "qwen38-ie026", "prompt": prompt,
                                   "add_special_tokens": False})["tokens"]
    if completion(prompt_ids, 4)["ids"] != serial["ids"][:4]:
        raise ValueError("token-ID prompt did not reproduce the held-out history")

    cases = {}
    marked_comparison = None
    for offset, width in GEOMETRIES:
        prefix = prompt_ids + serial["ids"][:offset]
        geometry = f"{offset}/{width}"
        if target is not None and digest(prefix) != target["cases"][geometry]["prefix"]:
            raise ValueError(f"{geometry} forced history changed")
        if position_scores:
            (first, first_metrics), (repeat, repeat_metrics) = (
                measured_completion(prefix, width) for _ in range(2)
            )
        else:
            first, repeat = completion(prefix, width), completion(prefix, width)
        if first != repeat:
            raise ValueError(f"held-out forced replay was unstable at {offset}/{width}")
        cases[geometry] = {
            "prefix": digest(prefix),
            "ids": digest(first["ids"]),
            "scores": digest(first["scores"]),
            "first_ids_match_archived": first["ids"][0] == serial["ids"][offset],
        }
        if position_scores:
            if len(first["scores"]) != width:
                raise ValueError("position score inventory changed")
            cases[geometry].update(
                score_rows=[digest(row) for row in first["scores"]],
                request_metrics=[first_metrics, repeat_metrics],
            )
        if geometry == marked_window:
            observed, observed_metrics = measured_completion(prefix, width, "ie026-native-verifier")
            after, after_metrics = measured_completion(prefix, width)
            if after != first or after_metrics != first_metrics or repeat_metrics != first_metrics:
                raise ValueError(f"{geometry} unmarked controls changed around marked request")
            if observed_metrics != first_metrics:
                raise ValueError(f"{geometry} marked request scheduler counters changed")
            marked_case = {
                "prefix": digest(prefix), "ids": digest(observed["ids"]),
                "scores": digest(observed["scores"]),
                "score_rows": [digest(row) for row in observed["scores"]],
            }
            marked_comparison = compare_scored_panel(
                {geometry: target["cases"][geometry]}, {geometry: marked_case}, (geometry,),
            )
            marked_comparison.update(geometry=geometry, request_metrics=observed_metrics)
    result = {"mode": mode, "fixture": key, "natural_exact": natural_exact,
              "natural_metrics": natural_delta, "cases": cases}
    if target is not None:
        result["candidate_vs_serial"] = compare_scored_panel(target["cases"], cases, inventory)
        result["candidate_vs_serial_natural_exact"] = natural == serial
    if marked_window is not None:
        result["marked_window_vs_serial"] = marked_comparison
    with output.open("x") as sink:
        json.dump(result, sink, indent=2)
        sink.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "mtp"))
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--position-scores", action="store_true")
    parser.add_argument("--candidate-reference", type=Path,
                        help="pinned held-out score receipt for a live MTP candidate")
    parser.add_argument("--marked-window", choices=("1/4",),
                        help="separately score the authenticated focal observer window")
    run(**vars(parser.parse_args()))

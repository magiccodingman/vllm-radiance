"""Probe the held-out transaction-isolation history using the pinned stock arms."""

import argparse
import json
from pathlib import Path

from check_qwen38_mtp_forced_prefix import completion, metric_delta, post
from qwen38_mtp_wire_capture import FIXTURES, STATS, complete, digest, metric_counts


def run(mode, output, archive):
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

    before = metric_counts()
    _, natural = complete(prompt)
    if natural != archived[mode]:
        raise ValueError(f"held-out {mode} natural wire changed")
    natural_delta = metric_delta(before, metric_counts())
    if any((natural_delta[name] > 0) != (mode == "mtp") for name in STATS):
        raise ValueError(f"unexpected {mode} native speculation metrics")
    prompt_ids = post("/tokenize", {"model": "qwen38-ie026", "prompt": prompt,
                                   "add_special_tokens": False})["tokens"]
    if completion(prompt_ids, 4)["ids"] != serial["ids"][:4]:
        raise ValueError("token-ID prompt did not reproduce the held-out history")

    cases = {}
    for offset, width in ((1, 1), (1, 4), (24, 4)):
        prefix = prompt_ids + serial["ids"][:offset]
        first, repeat = completion(prefix, width), completion(prefix, width)
        if first != repeat:
            raise ValueError(f"held-out forced replay was unstable at {offset}/{width}")
        cases[f"{offset}/{width}"] = {
            "prefix": digest(prefix),
            "ids": digest(first["ids"]),
            "scores": digest(first["scores"]),
            "first_ids_match_archived": first["ids"][0] == serial["ids"][offset],
        }
    with output.open("x") as sink:
        json.dump({"mode": mode, "fixture": key, "natural_exact": True,
                   "natural_metrics": natural_delta, "cases": cases}, sink, indent=2)
        sink.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "mtp"))
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    run(**vars(parser.parse_args()))

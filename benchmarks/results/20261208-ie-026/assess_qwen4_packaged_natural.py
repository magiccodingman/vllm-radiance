"""Authenticate that both packaged prefill sites served every paired call."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics

from assess_qwen4_full_graph_telemetry import assess as assess_graph
from check_qwen4_packaged_natural import COMPLETION_TOKENS, STREAM_TOKENS, TASKS

REQUEST = re.compile(r"cmpl-ie026-mhm-(stock|cert)-(\d+)-0(?:-[0-9a-f]{8})?")
SITES = {"gdn_qkvz", "main_qkv"}


def assess(root, tp_size=2):
    if tp_size not in (1, 2):
        raise ValueError("expected TP1 or TP2")
    capture = root / "capture"
    expected_files = {f"rank{rank}.jsonl" for rank in range(tp_size)}
    if {path.name for path in capture.glob("rank*.jsonl")} != expected_files:
        raise ValueError("capture ranks do not match declared tensor parallel size")
    cases = json.loads((root/"natural-panel.json").read_bytes())
    expected = {}
    serial = 500
    for task in TASKS:
        controls = cases[task]["temperature_controls"]
        if set(controls) != {"0", "0.6"}:
            raise ValueError("paired temperature controls are incomplete")
        rows = controls["0"]["prompt_tokens"]
        if rows != controls["0.6"]["prompt_tokens"] or not 1 <= rows <= 512:
            raise ValueError("prompt extent varied between controls")
        for arm in ("stock", "cert", "cert", "stock") * 3:
            serial += 1
            expected[serial] = (task, arm, rows)
    evidence = {}
    for rank in range(tp_size):
        events = {}
        for line in (root/"capture"/f"rank{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            match = REQUEST.fullmatch(row["request"])
            if match is None:
                raise ValueError("unexpected dispatch request ID")
            arm, tag = match.groups()
            serial = int(tag)
            task, wanted, rows = expected[serial]
            if (row["rank"], row["mode"], arm, row["rows"], row["graph_mode"]) != (
                    rank, wanted, wanted, rows, "NONE"):
                raise ValueError("wrong installed descriptor or dispatch")
            key = (serial, row["site"])
            if key in events or row["site"] not in SITES:
                raise ValueError("duplicate or unexpected projection receipt")
            if arm == "cert" and (not math.isfinite(row["certified_ms"])
                                  or row["certified_ms"] <= 0 or row["temporary_bytes"] <= 0):
                raise ValueError("certified dispatch did not return timing and workspace evidence")
            events[key] = row
        if events.keys() != {(tag, site) for tag in expected for site in SITES}:
            raise ValueError("missing installed dispatch receipt")
        evidence[str(rank)] = len(events)
        for task in TASKS:
            cases[task].setdefault("certified_projection", {})[rank] = {
                site: {
                    "median_ms": statistics.median(
                        row["certified_ms"] for (tag, actual), row in events.items()
                        if actual == site and expected[tag][:2] == (task, "cert")
                    ),
                    "max_temporary_bytes": max(
                        row["temporary_bytes"] for (tag, actual), row in events.items()
                        if actual == site and expected[tag][:2] == (task, "cert")
                    ),
                } for site in sorted(SITES)
            }
    return {"image": (root/"target/image-id.txt").read_text().strip(),
            "mode": "eager", "tp_size": tp_size, "guarded_events": evidence, "cases": cases}


def compare_eager(result, eager):
    if eager["mode"] != "eager" or any(
            result[key] != eager[key] for key in ("image", "tp_size", "guarded_events")):
        raise ValueError("eager comparison requires the same image and rank/site counts")
    parity = {}
    for task in TASKS:
        actual = result["cases"][task]["temperature_controls"]
        reference = eager["cases"][task]["temperature_controls"]
        parity[task] = {}
        for temperature in ("0", "0.6"):
            current = actual[temperature]
            prior = reference[temperature]
            if current["prompt_tokens"] != prior["prompt_tokens"]:
                raise ValueError("eager comparison changed prompt extent")
            parity[task][temperature] = {}
            for arm in ("stock", "cert"):
                a, b = current["arms"][arm], prior["arms"][arm]
                parity[task][temperature][arm] = {
                    "repeats_exact": a["repeat_wire_exact"] and b["repeat_wire_exact"],
                    "ids_exact": a["output_sha256"] == b["output_sha256"],
                    "returned_logprobs_exact": a["score_sha256"] == b["score_sha256"],
                }
    return parity


def qualify_full(result, eager, log):
    graph = assess_graph(log)
    expected_prefill = Counter()
    for task in TASKS:
        rows = result["cases"][task]["temperature_controls"]["0"]["prompt_tokens"]
        expected_prefill[(rows, rows, 0)] += 12
    observed_prefill = {
        (row["unpadded"], row["padded"], row["padding"]): row["iterations"]
        for row in graph if row["mode"] == "NONE"
    }
    if observed_prefill != expected_prefill:
        raise ValueError("native telemetry did not account for all measured prefill geometries")
    expected_decode = len(TASKS) * (
        8 * (COMPLETION_TOKENS - 1) + 4 * (STREAM_TOKENS - 1)
    )
    if sum(row["iterations"] for row in graph if row["mode"] == "FULL") != expected_decode:
        raise ValueError("native telemetry did not account for all measured decode steps")
    return {**result, "mode": "eager_prefill_full_decode", "native_graph": graph,
            "against_eager": compare_eager(result, eager)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    p.add_argument("--eager-reference", type=Path)
    args = p.parse_args()
    result = assess(args.root, args.tp_size)
    if args.eager_reference:
        result = qualify_full(result, json.loads(args.eager_reference.read_bytes()),
                              (args.root / "full-replay-window.log").read_text())
    print(json.dumps(result, indent=2, allow_nan=False))

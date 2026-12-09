"""Qualify a guarded GDN substitution against every recorded verifier row."""

import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess as assess_window
from assess_expanded_window import data
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json, require_sha
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


def normalized_verifier(root):
    streams = data(root)
    report = []
    for arm in read_rows(root / "held-width3.json"):
        outputs = []
        for request in arm["outputs"]:
            key = request["owner"]
            owner = "ie004-" + key
            saved = private_json(root / "history" / f"{key}.json")
            authenticate(saved)
            history = ForcedHistory(tuple(saved["prefix"]), tuple(saved["suffix"]))
            if request["history_sha256"] != history.sha256 or not request["exact"]:
                raise ValueError("serving verifier history is outside the frozen scope")
            result = []
            for stream in streams:
                rows = [row for row in stream if exact_native_id(row["request"], owner)]
                native_logit_observations(rows, history, request["committed"])
                fingerprints = [
                    {name: value for name, value in row.items() if name != "request"}
                    for row in rows
                ]
                for row in fingerprints:
                    require_sha(row["sha256"])
                result.append(fingerprints)
            outputs.append(dict(request={k: v for k, v in request.items() if k != "owner"},
                                streams=result))
        report.append(dict(label=arm["label"], outputs=outputs))
    return report


def assess(run, control, *, verifier_position, sites):
    if not 1 <= len(sites) <= 8 or len(set(sites)) != len(sites) or min(sites) < 0:
        raise ValueError("expected one to eight sealed GDN sites")
    original_geometry = assess_window(control, verifier_position, include_fingerprints=True)
    observed_geometry = assess_window(run, verifier_position, include_fingerprints=True)
    if [arm["rows"] for arm in original_geometry["arms"]] != [
        arm["rows"] for arm in observed_geometry["arms"]
    ]:
        raise ValueError("candidate changed physical verifier ownership")
    original = normalized_verifier(control)
    observed = normalized_verifier(run)
    comparisons = []
    for frozen, current in zip(original, observed, strict=True):
        if current["label"] != frozen["label"]:
            raise ValueError("candidate changed the frozen arm inventory")
        for a, b in zip(frozen["outputs"], current["outputs"], strict=True):
            counts = []
            for before, after in zip(a["streams"], b["streams"], strict=True):
                if [{k: v for k, v in row.items() if k != "sha256"} for row in before] != [
                    {k: v for k, v in row.items() if k != "sha256"} for row in after
                ]:
                    raise ValueError("candidate changed native verifier row custody or ABI")
                counts.append(dict(compared=len(before), changed=[
                    x["position"] for x, y in zip(before, after, strict=True) if x["sha256"] != y["sha256"]
                ]))
            comparisons.append(dict(arm=current["label"], case=b["request"]["case"],
                                    request_exact=a["request"] == b["request"], streams=counts))

    captures = run / "captures"
    frames = read_rows(captures / "ie023-natural-rank0.jsonl")
    expected_batches = [frame["batch"] for frame in frames if frame["graph_mode"] == "FULL"
                        and frame["batch"] in (4, 8) and frame["selected"] == frame["batch"]]
    if expected_batches.count(8) < len(observed_geometry["arms"]):
        raise ValueError("missing an owned M8 verifier graph for each arm")
    dispatch = []
    for rank in (0, 1):
        rows = read_rows(captures / f"gdn-verifier-graph-trial-rank{rank}.jsonl")
        if [row["batch"] for row in rows] != expected_batches:
            raise ValueError("GDN dispatch audit is not aligned with the owned FULL graph frames")
        if any(row["graph_mode"] != "FULL" or row["sites"] != sorted(sites) for row in rows):
            raise ValueError("candidate was not executed at every intended site")
        dispatch.append(dict(rank=rank, observations=rows))

    return dict(frozen_exact=all(c["request_exact"] and not any(x["changed"] for x in c["streams"])
                                 for c in comparisons),
                frozen_focal_exact=original_geometry == observed_geometry,
                comparisons=comparisons, dispatch=dispatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--sites", type=int, nargs="+", required=True)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

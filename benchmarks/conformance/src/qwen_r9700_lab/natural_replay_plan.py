"""Select an actual failing commit and its two native peer histories."""

import argparse
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError, authenticate, digest, private_json, seal, write_private
from .natural_telemetry import committed_position_row


def build_plan(witness, telemetry, index):
    for document in (witness, telemetry):
        authenticate(document)
    if telemetry["witness_sha256"] != witness["sha256"]:
        raise DiagnosticError("scheduler telemetry refers to a different natural witness")
    try:
        failure = witness["failures"][index]
        native = telemetry["failures"][index]
        prompts = witness["prompt_ids"]["peers"]
    except (KeyError, IndexError) as exc:
        raise DiagnosticError("capture is missing the selected failure or private prompt fixture") from exc
    if (index < 0 or failure["comparison"] != "target_vs_verifier"
            or native["comparison"] != failure["comparison"]
            or native["request_index"] != failure["request_index"]
            or len(prompts) != 2
            or list(map(digest, prompts)) != witness["fixture"]["prompt_sha256"]):
        raise DiagnosticError("native failure identity or peer prompt hashes differ")
    request = failure["request_index"]
    offset = failure["first_differing_committed_index"]
    if offset is None:
        raise DiagnosticError("selected failure lacks a differing committed token")
    position = len(prompts[request]) + offset - 1
    histories = {}
    for side in ("left", "right"):
        row, logical_row = committed_position_row(native[side]["verifier_rows"], position)
        completion = failure[f"{side}_peer_completions"][request]
        if row["sampled_ids"][logical_row] != completion[offset]:
            raise DiagnosticError("native sampled result disagrees with the serving receipt")
        histories[side] = {
            "peers": [{"prefix": prompt, "observed_completion": output}
                      for prompt, output in zip(prompts, failure[f"{side}_peer_completions"], strict=True)],
            "observed_native_step": row,
            "row_in_native_step": logical_row,
            "arrival_first_index": failure["arrival_first_indices"][side == "right"],
            "wave": failure[f"{side}_wave"],
        }
    return seal({
        "schema": "radiance/natural-replay-plan/v1",
        "witness_sha256": witness["sha256"], "telemetry_sha256": telemetry["sha256"],
        "request_index": request, "first_differing_committed_index": offset,
        "decision_position": position, "common_generated_prefix": failure["common_generated_prefix"],
        "fixture": witness["fixture"], "histories": histories,
        "coverage": "natural reproduction required before forced replay can be considered matched",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("witness", "telemetry", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    plan = build_plan(private_json(args.witness), private_json(args.telemetry), args.index)
    write_private(args.output, plan)
    print(json.dumps({key: plan[key] for key in ("sha256", "request_index", "decision_position")}))


if __name__ == "__main__":
    main()

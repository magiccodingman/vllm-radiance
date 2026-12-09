"""Convert matched natural serving receipts to sealed diagnostic witnesses."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError, digest, integer, require_sha, seal, write_private


def load_waves(path):
    waves = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["arm"], integer(row["repeat"])
        if key in waves:
            raise DiagnosticError("duplicate natural-generation wave")
        if (len(row["outputs"]) != 2 or row["peak_request_count"] != 2
                or row["preemptions"] or row["external_hits"] or row["load_bytes"]
                or row["sample_errors"]):
            raise DiagnosticError("unmatched concurrent device-cache controls")
        for output in row["outputs"]:
            if not output["ids"] or not output["finish"] or output["cached"] <= 0:
                raise DiagnosticError("incomplete completion or missing device-cache hit")
            for token in output["ids"]:
                integer(token)
        waves[key] = row
    if not waves:
        raise DiagnosticError("no natural-generation waves")
    return waves


def compare_waves(left, right, comparison):
    if left["primer_ids"] != right["primer_ids"] or [
        row["cached"] for row in left["outputs"]
    ] != [row["cached"] for row in right["outputs"]]:
        raise DiagnosticError("primer IDs or logical device-cache hits differ")
    failures = []
    if left.get("arrival_gap_ms") != right.get("arrival_gap_ms"):
        raise DiagnosticError("arrival spacing differs")
    for index, (a, b) in enumerate(zip(left["outputs"], right["outputs"], strict=True)):
        if (a["ids"], a["finish"], a["text"]) == (b["ids"], b["finish"], b["text"]):
            continue
        first = next((i for i, (x, y) in enumerate(zip_longest(a["ids"], b["ids"]))
                      if x != y), None)
        failures.append({
            "comparison": comparison, "request_index": index,
            "left_wave": [left["arm"], left["repeat"]],
            "right_wave": [right["arm"], right["repeat"]],
            "first_differing_committed_index": first,
            "common_generated_prefix": a["ids"][:first] if first is not None else a["ids"],
            "left_peer_completions": [row["ids"] for row in left["outputs"]],
            "right_peer_completions": [row["ids"] for row in right["outputs"]],
            "finish": [a["finish"], b["finish"]],
            "left_request_ids": [row.get("request_id") for row in left["outputs"]],
            "right_request_ids": [row.get("request_id") for row in right["outputs"]],
            "arrival_first_indices": [left.get("arrival_first_index"), right.get("arrival_first_index")],
            "cached_tokens": [row["cached"] for row in left["outputs"]],
        })
    return failures


def build_witness(target_path, verifier_path, execution, *, include_cross_mode=True):
    require_sha(execution)
    target, verifier = map(load_waves, (target_path, verifier_path))
    if target.keys() != verifier.keys():
        raise DiagnosticError("target/verifier wave sets differ")
    failures = []
    if include_cross_mode:
        for key in sorted(target):
            if target[key].get("arrival_first_index") != verifier[key].get("arrival_first_index"):
                raise DiagnosticError("target/verifier admission order differs")
            failures.extend(compare_waves(target[key], verifier[key], "target_vs_verifier"))
    modes = (("target", target), ("verifier", verifier)) if include_cross_mode else (("within_mode", verifier),)
    for label, waves in modes:
        for repeat in sorted({repeat for _, repeat in waves}):
            try:
                left, right = waves["device-a", repeat], waves["device-b", repeat]
            except KeyError as exc:
                raise DiagnosticError("missing paired device repeatability control") from exc
            failures.extend(compare_waves(left, right, label + "_repeatability"))
    return seal({
        "schema": "radiance/natural-failure/v1", "execution_sha256": execution,
        "receipt_sha256": [digest(target_path.read_text()), digest(verifier_path.read_text())],
        "failures": failures,
        "coverage": {
            "canonical_prompt_ids": False, "natural_scheduler_rows": False,
            "proposal_acceptance_rejection": False, "logical_cache_identity": False,
            "note": "receipt-only evidence; use original fixture and matched live capture",
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "verifier", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--execution", required=True)
    args = parser.parse_args()
    witness = build_witness(args.target, args.verifier, args.execution)
    if witness["failures"]:
        write_private(args.output, witness)
        print(json.dumps({"sha256": witness["sha256"], "failures": len(witness["failures"])}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

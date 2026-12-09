"""Adapter for partial Qwen4 serving receipts, independent of the worker ABI."""

from collections import Counter
from itertools import zip_longest
import argparse
import json
from pathlib import Path
import re

from .diagnostic_contract import Boundary, DiagnosticError, Observation
from .serving_observations import ServingObservation, compare_partial

REQUEST = re.compile(r"-(device|host)-([ab])-([0-9]+)-([0-9]+)-([0-9]+)-([0-9]+)-[a-f0-9]+$")


def completed_outputs(root):
    outputs = {}
    for line in (root / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        for index, out in enumerate(row["outputs"]):
            key = row["arm"], row["repeat"], index
            if key in outputs or not out["ids"]:
                raise DiagnosticError("duplicate or empty serving completion")
            outputs[key] = out["ids"]
    return outputs


def observations(root, rank, limits, prompt_tokens):
    with (root / "captures" / f"rank-{rank}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            match = REQUEST.search(row["request"])
            if match is None:
                continue
            scope, arm, repeat, witness, prompt, sample = match.groups()
            key = f"{scope}-{arm}", int(repeat), int(witness)
            pos = row["position"]
            if key not in limits or int(prompt) != prompt_tokens:
                continue
            if pos > prompt_tokens - 1 + limits[key]:
                continue
            yield ServingObservation(
                (*key, sample, row["token"]),
                Observation(pos, Boundary(row["layer"], row["boundary"]), row["sha256"]),
            )


def audit(left, right, prompt_tokens, ranks):
    a, b = completed_outputs(left), completed_outputs(right)
    if not a or a.keys() != b.keys():
        raise DiagnosticError("serving receipts have different or empty witness sets")
    limits = {
        key: next((i for i, (x, y) in enumerate(zip_longest(a[key], b[key])) if x != y), len(a[key]))
        for key in a
    }
    summary = []
    for rank in ranks:
        rows = compare_partial(
            observations(left, rank, limits, prompt_tokens),
            observations(right, rank, limits, prompt_tokens),
        )
        if not rows or not any(row.status in {"different", "exact_digest"} for row in rows):
            raise DiagnosticError(f"rank {rank} has no unambiguous paired observations")
        counts = Counter(row.status for row in rows)
        summary.append({"rank": rank, "counts": dict(counts)})
    return {"kind": "partial_serving", "output_cases": len(a),
            "exact_output_ids": sum(a[k] == b[k] for k in a), "ranks": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--prompt-tokens", required=True, type=int)
    parser.add_argument("--ranks", required=True, type=int, nargs="+")
    args = parser.parse_args()
    print(json.dumps(audit(args.left, args.right, args.prompt_tokens, args.ranks), indent=2))


if __name__ == "__main__":
    main()

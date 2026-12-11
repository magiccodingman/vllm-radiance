"""Separate the patched mixed requests from the matched untouched controls."""

import argparse
import json
from pathlib import Path

from assess_layer2_recurrence_state import compare_history


def read_lines(root, name):
    path = root / "observations" / name
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("oversized attention HC intervention receipt")
    return [json.loads(line) for line in path.read_text().splitlines()]


def assess_rank(stock, candidate, rank):
    taps = f"attention-mix-rank-{rank}.jsonl"
    left = read_lines(stock, taps)
    right = read_lines(candidate, taps)
    if len(left) != 24 or left != right:
        raise ValueError("pre-intervention HC stage fingerprints changed")

    interventions = read_lines(candidate, f"hc-up-intervention-rank-{rank}.jsonl")
    if len(interventions) != 2 or any(
        (r["rank"], r["rows"], r["start"], r["updated_words"]) != (rank, 2292, 128, 23)
        for r in interventions
    ):
        raise ValueError("unexpected HC-up intervention admissions")

    name = f"mixed-boundary-rank-{rank}.jsonl"
    left = read_lines(stock, name)
    right = read_lines(candidate, name)
    if len(left) != 1680 or len(right) != len(left):
        raise ValueError("incomplete outer boundary evidence")

    result = []
    for offset in range(0, len(left), 280):
        portion = list(zip(left[offset:offset + 280], right[offset:offset + 280], strict=True))
        for a, b in portion:
            if any(a[key] != b[key] for key in ("layer", "stage", "rows", "rank", "dtype", "row_shape")):
                raise ValueError("paired outer descriptors differ")
        rows = portion[0][0]["rows"]
        changed = [(a["layer"], a["stage"]) for a, b in portion if a["row_sha256"] != b["row_sha256"]]
        blocks = compare_history(*(row for row in next(
            (pair for pair in portion if pair[0]["layer"] == 0
             and pair[0]["stage"] == "attention-input")
        )))
        if rows != 2292 and (changed or blocks):
            raise ValueError("an untouched geometry changed")
        result.append({"rows": rows, "changed_attention_input_blocks": blocks,
                       "first_sampled_boundary_change": changed[0] if changed else None,
                       "changed_sampled_boundaries": len(changed)})
    return result


def assess_wire(stock, candidate, ranks):
    from assess_grouped_wire import comparisons

    geometry = [run["rows"] for run in ranks[0]]
    if geometry != [run["rows"] for run in ranks[1]]:
        raise ValueError("TP ranks disagree on request geometry")
    report = []
    for index, rows in enumerate(geometry):
        arm = "solo" if index < 3 else "grouped"
        file = f"{index % 3}.json"
        left = json.loads((stock / arm / file).read_bytes())
        right = json.loads((candidate / arm / file).read_bytes())
        if left.keys() != right.keys() or (rows != 2292 and left != right):
            raise ValueError("an untouched wire changed")
        report.append({"rows": rows, "arm": arm,
                       "roles": {role: comparisons([(left[role], right[role])])[0] for role in left}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    ranks = [assess_rank(args.stock, args.candidate, rank) for rank in (0, 1)]
    print(json.dumps({"ranks": ranks, "wire": assess_wire(args.stock, args.candidate, ranks)}, indent=2))


if __name__ == "__main__":
    main()

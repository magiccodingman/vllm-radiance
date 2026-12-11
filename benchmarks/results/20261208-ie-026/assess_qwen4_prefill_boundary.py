"""Find the first differing Qwen4 decoder boundary in matched repeats."""

import argparse
import itertools
import json
from pathlib import Path

from ie026_qwen4_prefill_boundary import DECODE_POSITIONS, MIXED_ROWS, POSITIONS


STAGES = ("entry", "attention-input", "attention-output", "mlp-hc-residual",
          "mlp-hc-injection", "mlp-input", "mlp-output")


def assess_decode(directory):
    order = [(layer, stage) for layer in range(40) for stage in STAGES]
    results = []
    for rank in (0, 1):
        path = directory / f"decode-boundary-rank-{rank}.jsonl"
        captures = [json.loads(line) for line in path.read_text().splitlines()]
        if len(captures) != len(DECODE_POSITIONS) * 3 * len(order):
            raise ValueError(f"incomplete rank {rank} decode captures")
        for position in DECODE_POSITIONS:
            records = [capture for capture in captures if capture["position"] == position]
            repeats = [records[i:i + len(order)] for i in range(0, len(records), len(order))]
            if len(repeats) != 3 or any(
                [(x["layer"], x["stage"]) for x in repeat] != order for repeat in repeats
            ) or any(x["rank"] != rank for x in records):
                raise ValueError(f"invalid rank {rank} position {position} decode sequence")
            for i, j in itertools.combinations(range(3), 2):
                paired = list(zip(repeats[i], repeats[j], strict=True))
                if any(a["dtype"] != b["dtype"] or a["row_shape"] != b["row_shape"] for a, b in paired):
                    raise ValueError("matched decode descriptors differ")
                first = next(
                    ({"layer": a["layer"], "stage": a["stage"]} for a, b in paired if a["sha256"] != b["sha256"]),
                    None,
                )
                results.append({"rank": rank, "position": position, "repeats": [i, j], "first_difference": first})
    return results


def assess(directory, full=False, mixed=False):
    full = full or mixed
    order = [(layer, stage) for layer in range(40 if full else 4) for stage in STAGES]
    coordinates_by_length = {rows: POSITIONS[2164] for rows in MIXED_ROWS} if mixed else POSITIONS
    results = []
    for rank in (0, 1):
        if full:
            label = "mixed" if mixed else "full"
            path = directory / f"{label}-boundary-rank-{rank}.jsonl"
            captures = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            captures = [json.loads(path.read_text()) for path in sorted(directory.glob(f"early-rank-{rank}-event-*.json"))]
        if len(captures) != 6 * len(order):
            raise ValueError(f"incomplete rank {rank} prefill captures")
        if any(event["rows"] not in coordinates_by_length for event in captures):
            raise ValueError(f"unexpected rank {rank} prefill geometry")
        repeats_by_length = {}
        for length, coordinates in coordinates_by_length.items():
            records = [capture for capture in captures if capture["rows"] == length]
            if len(records) % len(order) or ((not mixed or length == MIXED_ROWS[0]) and len(records) != 3 * len(order)):
                counts = {rows: sum(record["rows"] == rows for record in captures)
                          for rows in coordinates_by_length}
                raise ValueError(
                    f"incomplete rank {rank} length {length} captures: "
                    f"records by actual batch geometry {counts}, {len(order)} records per sweep"
                )
            repeats = [records[i:i + len(order)] for i in range(0, len(records), len(order))]
            for repeat in repeats:
                if [(event["layer"], event["stage"]) for event in repeat] != order or any(
                    event["rank"] != rank or set(event["row_sha256"]) != set(map(str, coordinates))
                    for event in repeat
                ):
                    raise ValueError(f"invalid rank {rank} length {length} stage sequence")
            if repeats:
                repeats_by_length[length] = repeats
        geometries = itertools.combinations_with_replacement(repeats_by_length, 2) if mixed else (
            (length, length) for length in coordinates_by_length
        )
        for length, other in geometries:
            coordinates = coordinates_by_length[length]
            left_repeats = range(len(repeats_by_length[length]))
            right_repeats = range(len(repeats_by_length[other]))
            pairs = (itertools.combinations(left_repeats, 2) if length == other
                     else itertools.product(left_repeats, right_repeats))
            for i, j in pairs:
                paired = list(zip(repeats_by_length[length][i], repeats_by_length[other][j], strict=True))
                if any(a["dtype"] != b["dtype"] or a["row_shape"] != b["row_shape"] for a, b in paired):
                    raise ValueError("matched prefill descriptors differ")
                first = {}
                for position in map(str, coordinates):
                    first[position] = next(
                        ({"layer": a["layer"], "stage": a["stage"]} for a, b in paired
                         if a["row_sha256"][position] != b["row_sha256"][position]), None
                    )
                result = {"rank": rank, "rows": length, "repeats": [i, j], "first_difference": first}
                if mixed:
                    result["other_rows"] = other
                results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--decode", action="store_true")
    mode.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    results = assess_decode(args.observations) if args.decode else assess(args.observations, args.full, args.mixed)
    print(json.dumps(results, indent=2))

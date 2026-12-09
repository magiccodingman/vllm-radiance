"""Find the first differing Qwen4 decoder boundary in matched repeats."""

import argparse
import itertools
import json
from pathlib import Path

from ie026_qwen4_prefill_boundary import POSITIONS


STAGES = ("entry", "attention-input", "attention-output", "mlp-hc-residual",
          "mlp-hc-injection", "mlp-input", "mlp-output")
ORDER = [(layer, stage) for layer in range(4) for stage in STAGES]


def assess(directory):
    results = []
    for rank in (0, 1):
        captures = []
        for path in sorted(directory.glob(f"early-rank-{rank}-event-*.json")):
            captures.append(json.loads(path.read_text()))
        if len(captures) != 6 * len(ORDER):
            raise ValueError(f"incomplete rank {rank} prefill captures")
        for length, coordinates in POSITIONS.items():
            records = [capture for capture in captures if capture["rows"] == length]
            if len(records) != 3 * len(ORDER):
                raise ValueError(f"incomplete rank {rank} length {length} captures")
            repeats = [records[i:i + len(ORDER)] for i in range(0, len(records), len(ORDER))]
            for repeat in repeats:
                if [(event["layer"], event["stage"]) for event in repeat] != ORDER or any(
                    event["rank"] != rank or set(event["row_sha256"]) != set(map(str, coordinates))
                    for event in repeat
                ):
                    raise ValueError(f"invalid rank {rank} length {length} stage sequence")
            for i, j in itertools.combinations(range(3), 2):
                paired = list(zip(repeats[i], repeats[j], strict=True))
                if any(a["dtype"] != b["dtype"] or a["row_shape"] != b["row_shape"] for a, b in paired):
                    raise ValueError("matched prefill descriptors differ")
                first = {}
                for position in map(str, coordinates):
                    first[position] = next(
                        ({"layer": a["layer"], "stage": a["stage"]} for a, b in paired
                         if a["row_sha256"][position] != b["row_sha256"][position]), None
                    )
                results.append({"rank": rank, "rows": length, "repeats": [i, j], "first_difference": first})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.observations), indent=2))

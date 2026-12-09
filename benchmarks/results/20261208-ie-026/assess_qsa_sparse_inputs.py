"""Compare exact sparse-attention operand fingerprints within and across arms."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

from radiance_qsa_attention_order_replay import _DECODE_POSITIONS, _PASSIVE_ROWS


FIELDS = ("q", "ordered_indices", "membership", "k", "v", "output")


def changed_fields(left, right):
    return [field for field in FIELDS if left[f"{field}_sha256"] != right[f"{field}_sha256"]]


def assess_decode(directory):
    groups = defaultdict(list)
    receipts = {}
    for path in sorted(directory.glob("decode-sparse-rank-*-step-*.json")):
        raw = path.read_bytes()
        record = json.loads(raw)
        rank, position = record["rank"], record["position"]
        if not path.name.startswith(f"decode-sparse-rank-{rank}-"):
            raise ValueError(f"rank in sparse receipt does not match filename: {path.name}")
        groups[rank, position].append(record)
        receipts[path.name] = hashlib.sha256(raw).hexdigest()
    if set(groups) != {(rank, position) for rank in (0, 1) for position in _DECODE_POSITIONS}:
        raise ValueError("missing or unexpected decode sparse cell")
    pairs = []
    for (rank, position), records in sorted(groups.items()):
        if len(records) != 3:
            raise ValueError("each decode sparse cell must have exactly three repetitions")
        for (i, left), (j, right) in itertools.combinations(enumerate(records), 2):
            pairs.append({"rank": rank, "position": position, "repeats": [i, j],
                          "changed": changed_fields(left, right)})
    return {"fingerprints": receipts, "pairs": pairs}


def assess(directory, matched):
    groups = defaultdict(list)
    receipts = {}
    for path in sorted(directory.glob("sparse-rank-*-step-*.json")):
        raw = path.read_bytes()
        record = json.loads(raw)
        positions = {str(position) for position in _PASSIVE_ROWS[record["rows"]]}
        if set(record["positions"]) != positions or any(
            set(row) != {f"{field}_sha256" for field in FIELDS} for row in record["positions"].values()
        ):
            raise ValueError(f"incomplete sparse operand fingerprints in {path.name}")
        key = (record["rank"], record["rows"], record.get("selection", "stock"))
        groups[key].append(record["positions"])
        receipts[path.name] = hashlib.sha256(raw).hexdigest()
    modes = ("stock", "canonical_ties") if matched else ("stock",)
    if set(groups) != {(rank, rows, mode) for rank in (0, 1) for rows in _PASSIVE_ROWS for mode in modes}:
        raise ValueError("missing or unexpected sparse witness cell")
    if any(len(records) != 3 for records in groups.values()):
        raise ValueError("each sparse witness cell must have exactly three repetitions")
    pairs = []
    for rank in (0, 1):
        for rows in _PASSIVE_ROWS:
            for left_mode, right_mode in itertools.combinations_with_replacement(modes, 2):
                left, right = groups[rank, rows, left_mode], groups[rank, rows, right_mode]
                repeats = (itertools.combinations(range(3), 2) if left_mode == right_mode
                           else itertools.product(range(3), repeat=2))
                for i, j in repeats:
                    changed = {
                        position: changed_fields(left[i][position], right[j][position])
                        for position in left[i]
                    }
                    pairs.append({"rank": rank, "rows": rows, "modes": [left_mode, right_mode],
                                  "repeats": [i, j], "changed": changed})
    return {"fingerprints": receipts, "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matched", action="store_true")
    mode.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    results = assess_decode(args.observations) if args.decode else assess(args.observations, args.matched)
    print(json.dumps(results, indent=2))

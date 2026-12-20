#!/usr/bin/env python3
"""Check a focal QSA top-k selection against its observed visible scores."""

import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path


def selection(frame):
    scores = frame["scores"]
    indices = frame["selected_indices"]
    count, width = frame["visible"], frame["selected_width"]
    if len(scores) != count or len(indices) != width or not 1 <= width <= count:
        raise ValueError("invalid selector evidence dimensions")
    if any(not math.isfinite(x) for x in scores):
        raise ValueError("nonfinite visible scores")
    if len(set(indices)) != width or any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError("selection contains invalid or duplicate visible indices")
    chosen = set(indices)
    excluded = [x for i, x in enumerate(scores) if i not in chosen]
    margin = min(scores[i] for i in chosen) - max(excluded) if excluded else None
    return {"cutoff_margin": margin, "topk_valid": margin is None or margin >= 0,
            "order_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
            "membership_sha256": hashlib.sha256(json.dumps(sorted(indices)).encode()).hexdigest()}


def compare(a, b):
    if a["visible"] != b["visible"] or a["selected_width"] != b["selected_width"]:
        raise ValueError("paired selector descriptor changed")
    left, right = a["scores"], b["scores"]
    return {
        "same_q": a["q_sha256"] == b["q_sha256"],
        "same_logical_k": a["logical_k_sha256"] == b["logical_k_sha256"],
        "same_scores": a["score_sha256"] == b["score_sha256"],
        "different_visible_scores": sum(x != y for x, y in zip(left, right)),
        "max_score_delta": max(abs(x-y) for x, y in zip(left, right)),
        "same_selection_order": a["selected_indices"] == b["selected_indices"],
        "same_selection_set": set(a["selected_indices"]) == set(b["selected_indices"]),
    }


def assess(root):
    grouped = defaultdict(list)
    for path in sorted(root.glob("qsa-rank-*-step-*.json")):
        payload = path.read_bytes()
        frame = json.loads(payload)
        key = (frame["rank"], frame["layer"], frame["rows"], frame["position"])
        grouped[key].append((hashlib.sha256(payload).hexdigest(), frame))
    return [
        {"rank": rank, "layer": layer, "rows": rows, "position": position,
         "visible": items[0][1]["visible"], "selected_width": items[0][1]["selected_width"],
         "captures": [dict(sha256=digest, **selection(frame)) for digest, frame in items],
         "pairs": [compare(a[1], b[1]) for a, b in combinations(items, 2)]}
        for (rank, layer, rows, position), items in sorted(grouped.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = assess(args.directory)
    if not report:
        raise SystemExit("no focal selector evidence")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

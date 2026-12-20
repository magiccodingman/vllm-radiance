"""Compare QSA operand, score, and cutoff evidence from repeated prefills."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path


SITES = {(2056, 19, 2054), (2164, 7, 2055), (2164, 3, 2064)}


def cutoff(event):
    scores = event["scores"]
    selected = set(event["selected_indices"])
    width = event["selected_width"]
    if (len(scores) != event["visible"] or len(selected) != width
            or len(event["selected_indices"]) != width or not 0 < width < len(scores)
            or not all(type(i) is int and 0 <= i < len(scores) for i in selected)
            or not all(math.isfinite(score) for score in scores)):
        raise ValueError("invalid QSA cutoff evidence")
    selected_min = min(scores[i] for i in selected)
    excluded_max = max(score for i, score in enumerate(scores) if i not in selected)
    return selected, selected_min - excluded_max


def assess(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("qsa-rank-*-step-*.json")):
        event = json.loads(path.read_text())
        layer = int(event["layer"].split(".layers.", 1)[1].split(".", 1)[0])
        groups[event["rank"], event["rows"], layer, event["position"]].append(event)
    if set(groups) != {(rank, *site) for rank in (0, 1) for site in SITES}:
        raise ValueError("missing or unexpected focal site")
    results = []
    for (rank, rows, layer, position), events in sorted(groups.items()):
        if len(events) != 3 or len({event["visible"] for event in events}) != 1:
            raise ValueError("expected exactly three matched repeats")
        boundaries = [cutoff(event) for event in events]
        for i, j in itertools.combinations(range(3), 2):
            left, right = events[i], events[j]
            a, gap_a = boundaries[i]
            b, gap_b = boundaries[j]
            changed = sorted(a ^ b)
            results.append({
                "rank": rank, "rows": rows, "layer": layer, "position": position, "repeats": [i, j],
                "q_exact": left["q_sha256"] == right["q_sha256"],
                "k_exact": left["logical_k_sha256"] == right["logical_k_sha256"],
                "scores_exact": left["score_sha256"] == right["score_sha256"],
                "max_score_delta": max(abs(x - y) for x, y in zip(left["scores"], right["scores"])),
                "order_exact": left["selected_indices"] == right["selected_indices"],
                "cutoff_gaps": [gap_a, gap_b],
                "changed_membership": [
                    {"block": block, "scores": [left["scores"][block], right["scores"][block]],
                     "selected": [block in a, block in b]} for block in changed
                ],
            })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.observations), indent=2))

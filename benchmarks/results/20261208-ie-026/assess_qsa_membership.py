"""Compare passive QSA selection fingerprints across repeated prefills."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path


def assess(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("canonical-rank-*-event-*.json")):
        event = json.loads(path.read_text())
        if event["order"] != "stock":
            raise ValueError(f"expected passive stock observation in {path}")
        key = (event["rank"], event["rows"], event["layer"])
        groups[key].append(event)
    expected = {(rank, rows) for rank in (0, 1) for rows in (2056, 2164)}
    if {(rank, rows) for rank, rows, _ in groups} != expected or len(groups) != 40:
        raise ValueError("expected ten layers per rank and length")
    layers = {layer for _, _, layer in groups}
    if len(layers) != 10:
        raise ValueError("layer panel differs across ranks or lengths")
    results = []
    for (rank, rows, layer), events in sorted(groups.items()):
        if len(events) != 3:
            raise ValueError("expected exactly three repeat observations")
        first = 2051
        for event in events:
            if event["first_competitive"] != first or any(
                len(event[field]) != rows - first for field in ("stock_order_sha256", "membership_sha256")
            ):
                raise ValueError("incomplete competitive row evidence")
        for (i, left), (j, right) in itertools.combinations(enumerate(events), 2):
            membership_changes = []
            order_only_changes = []
            for index in range(rows - first):
                if left["membership_sha256"][index] != right["membership_sha256"][index]:
                    membership_changes.append(first + index)
                elif left["stock_order_sha256"][index] != right["stock_order_sha256"][index]:
                    order_only_changes.append(first + index)
            results.append({
                "rank": rank, "rows": rows, "layer": layer, "repeats": [i, j],
                "membership_changes": membership_changes, "order_only_changes": order_only_changes,
            })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.observations), indent=2))

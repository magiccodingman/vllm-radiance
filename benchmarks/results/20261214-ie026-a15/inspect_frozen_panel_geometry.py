"""Read the scheduler geometry actually exercised by archived TP2 packet receipts."""

import argparse
import json
from pathlib import Path


def inspect(panel):
    per_rank = []
    for rank in (0, 1):
        files = sorted((panel / "observer").glob(f"packet-rank-{rank}-step-*.json"))
        rows = [json.loads(path.read_text()) for path in files]
        if not rows or any(row["rank"] != rank or row["graph_mode"] != "NONE" for row in rows):
            raise ValueError("expected eager archived TP2 packets on both ranks")
        if [row["step"] for row in rows] != list(range(len(rows))):
            raise ValueError("missing or reordered archived packets")
        per_rank.append([
            (tuple(row["positions"]), len(row["owners"]), row["real_rows"],
             tuple(row["proposed_drafts"])) for row in rows
        ])
    first, second = per_rank
    if first != second:
        raise ValueError("archived rank geometries disagree")
    return {
        "panel": panel.name,
        "steps_per_rank": len(first),
        "max_zero_based_position": max(max(positions) for positions, *_ in first),
        "max_peer_requests": max(peers for _, peers, *_ in first),
        "max_real_rows": max(real for _, _, real, _ in first),
        "max_drafts_per_request": max(max(drafts) for *_, drafts in first),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([inspect(panel) for panel in args.panels], indent=2))


if __name__ == "__main__":
    main()

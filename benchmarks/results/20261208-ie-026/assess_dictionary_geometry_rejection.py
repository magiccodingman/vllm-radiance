"""Map a rejected PLE verifier packet to frozen stock placements."""

import argparse
import json
from pathlib import Path

from assess_successor_stock_holdout import read


def identity(owner):
    return tuple(owner["positions"]), owner["input_hmac"], owner["proposal_hmac"]


def assess(root, stock):
    if (root / "exit-status.txt").read_text().strip() != "1":
        raise ValueError("expected the admission guard to stop the measured panel")
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("restored endpoint stream is missing")
    observer = root / "panel-1/observer"
    rejected = [read(path) for path in sorted(observer.glob("dictionary-geometry-rejected-rank-*-step-*.json"))]
    if [item["rank"] for item in rejected] != [0, 1]:
        raise ValueError("both TP ranks must independently report the rejected packet")
    a, b = rejected
    if {k: v for k, v in a.items() if k != "rank"} != {k: v for k, v in b.items() if k != "rank"}:
        raise ValueError("TP ranks disagree about the rejected verifier packet")
    if a["graph_mode"] != "NONE":
        raise ValueError("rejected packet used a different graph mode")
    reference = stock / "panel-1/observer"
    matches = {}
    ordered_matches = []
    actual = [identity(owner) for owner in a["owners"]]
    for path in sorted(reference.glob("packet-rank-0-step-*.json")):
        packet = read(path)
        starts = packet["query_starts"]
        ordered = []
        for slot, (start, stop) in enumerate(zip(starts, starts[1:])):
            key = (tuple(packet["positions"][start:stop]), packet["input_hmac"][slot], packet["proposal_hmac"][slot])
            ordered.append(key)
            matches.setdefault(key, []).append(dict(step=packet["step"], rows=packet["real_rows"], slot=slot))
        if ordered == actual and starts == a["query_starts"] and packet["real_rows"] == a["actual_rows"]:
            ordered_matches.append(packet["step"])
    observed = [{**owner, "stock_identity_matches": matches.get(identity(owner), [])}
                for owner in a["owners"]]
    return dict(restored_stream=stream, ranks=[0, 1], rejected_step=a["step"],
                expected_rows=a["expected_rows"], actual_rows=a["actual_rows"],
                expected_slot=a["expected_slot"], expected_positions=a["expected_positions"],
                query_starts=a["query_starts"], ordered_stock_packet_matches=ordered_matches, owners=observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stock", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock), indent=2))

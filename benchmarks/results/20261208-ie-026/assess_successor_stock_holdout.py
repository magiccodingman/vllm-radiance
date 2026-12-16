"""Grade a fresh stock held-out bracket using authenticated device packet receipts."""

import argparse
import json
from pathlib import Path


TASKS = ("csharp-dictionary", "idempotent-event")


def read(path):
    return json.loads(path.read_text())


def packets(observer, rank):
    return [read(path) for path in sorted(observer.glob(f"packet-rank-{rank}-step-*.json"))]


def opening(packet, slot):
    start, stop = packet["query_starts"][slot:slot + 2]
    return {
        "positions": packet["positions"][start:stop],
        "input_hmac": packet["input_hmac"][slot],
        "proposal_hmac": packet["proposal_hmac"][slot],
        "seed_hmac": packet["seed_hmac"][slot],
    }


def assess(root):
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("experimental endpoint restoration is unverified")
    panel = root / "panel-1"
    waves = ("off-before", "on", "off-after")
    reports = {wave: read(panel / f"{wave}.json") for wave in waves}
    positions = {wave: read(panel / f"{wave}-positions.json") for wave in waves}
    if not all(report["stable_solo"] for report in reports.values()):
        raise ValueError("unstable solo history")
    if any(report["comparisons"] != reports["on"]["comparisons"] for report in reports.values()):
        raise ValueError("observer altered the solo/paired comparison result")
    if not all(rows == positions["on"] for rows in positions.values()):
        raise ValueError("observer altered a returned position")
    left, right = [packets(panel / "observer", rank) for rank in (0, 1)]
    if not left or len(left) != len(right):
        raise ValueError("paired-rank ownership evidence is incomplete")
    first_solo, first_pair = {}, {}
    pair_counts = {}
    for step, (a, b) in enumerate(zip(left, right, strict=True)):
        if (a["rank"], b["rank"], a["step"], b["step"]) != (0, 1, step, step):
            raise ValueError("packet receipt chronology changed")
        for key in ("owners", "query_starts", "real_rows", "padded_rows", "positions",
                    "input_hmac", "proposal_hmac", "seed_hmac", "graph_mode", "status"):
            if a[key] != b[key]:
                raise ValueError(f"rank disagreement at step {step} for {key}")
        if a["graph_mode"] != "NONE" or a["status"] != "host_fixed_width":
            raise ValueError("unexpected verifier execution mode")
        owners = tuple(a["owners"])
        if len(owners) == 1 and not first_pair:
            first_solo.setdefault(owners[0], a)
        if len(owners) == 2:
            if len(set(owners)) != 2 or a["query_starts"] != [0, 4, 8]:
                raise ValueError("expected a genuine two-owner M8 verifier batch")
            first_pair.setdefault(owners, a)
            pair_counts[owners] = pair_counts.get(owners, 0) + 1
    if len(first_solo) != 2 or len(first_pair) != 2:
        raise ValueError("expected two solo owners followed by two independent paired waves")
    solo = list(first_solo.values())
    paired = list(first_pair.values())
    ordered_tasks = (TASKS, TASKS[::-1])
    comparisons = {}
    for index, task in enumerate(TASKS):
        baseline = opening(solo[index], 0)
        comparisons[task] = []
        for wave, order in enumerate(ordered_tasks):
            slot = order.index(task)
            candidate = opening(paired[wave], slot)
            if any(candidate[k] != baseline[k] for k in ("positions", "seed_hmac", "proposal_hmac")):
                raise ValueError("peer placement did not preserve the first seed, proposal and position")
            comparisons[task].append(dict(slot=slot, positions=candidate["positions"],
                                          input_exact=candidate["input_hmac"] == baseline["input_hmac"]))
    return dict(restored_stream=stream, observer_wire_parity=True, packets_per_rank=len(left),
                paired_packets=list(pair_counts.values()), first_verifier_rows=comparisons,
                stock_comparisons=reports["on"]["comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root), indent=2))

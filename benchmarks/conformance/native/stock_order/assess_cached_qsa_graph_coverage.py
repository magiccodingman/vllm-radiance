"""Join retained QSA committed-position receipts to actual runner graph modes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows


def assess(root, verifier):
    runs = rows(root, "held-width3.json")
    frames = [rows(root, f"captures/ie023-natural-rank{rank}.jsonl") for rank in (0, 1)]
    if not frames[0] or frames[0] != frames[1]:
        raise ValueError("runner frame receipts are absent or differ between ranks")
    cases = {}
    for wave in runs:
        for wire in wave["outputs"]:
            owner = wire["owner"]
            key = f"{wave['label']}:{wire['case']}"
            if owner in cases or any(key == value[0] for value in cases.values()):
                raise ValueError("duplicate graph owner or logical case")
            cases[owner] = key, wire["committed"]
    positions = defaultdict(set)
    for case, surface in verifier["fidelity"]["compared"]:
        if surface != "logits-rank0":
            continue
        key, position = case.rsplit(":position", 1)
        positions[key].add(int(position))
    if set(positions) != {case for case, _ in cases.values()}:
        raise ValueError("verifier positions do not cover the wire cases")

    owner_modes = defaultdict(lambda: defaultdict(set))
    batches = Counter()
    for frame in frames[0]:
        mode = frame["graph_mode"]
        if frame["selected"] != len(frame["rows"]) or not frame["rows"]:
            raise ValueError("runner frame escaped the observed ownership mask")
        slots = set()
        for owner, slot, position, first, end in frame["rows"]:
            if (owner not in cases or slot in slots or not 0 <= slot < frame["batch"]
                    or not first <= position < end):
                raise ValueError("invalid runner owner, slot or position")
            slots.add(slot)
            owner_modes[owner][position].add(mode)
        batches[mode, frame["batch"]] += 1

    coverage = {}
    for owner, (case, count) in cases.items():
        first = min(positions[case])
        if positions[case] != set(range(first, first + count)):
            raise ValueError("verifier positions are not the consecutive committed span")
        modes = owner_modes[owner]
        decode = sorted(positions[case] - {first})
        if first in modes or any(modes[pos] != {"FULL"} for pos in decode):
            raise ValueError("committed decode is missing or lacks exclusive FULL runner coverage")
        coverage[case] = dict(first_decision=first, first_decision_in_decode_trace=False,
                              full_decode_decisions=len(decode),
                              extra_decode_positions=len(set(modes) - positions[case]))
    return dict(rank_frame_equality=True, frames=len(frames[0]), cases=coverage,
                frame_geometry=[dict(mode=mode, rows=width, frames=count)
                                for (mode, width), count in sorted(batches.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, json.loads(args.verifier.read_text())), indent=2))

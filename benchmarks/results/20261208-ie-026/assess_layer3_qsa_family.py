"""Locate the first QSA difference after checking sealed input and probe fidelity."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines


STAGES = (
    "input", "raw-qkv", "effective-qkv", "attention-result",
    "projection-input", "projection-output",
)
BOUNDARIES = ("attention-input", "attention-output")


def groups(records, size):
    if not records or len(records) % size:
        raise ValueError("incomplete boundary capture")
    return [records[i:i + size] for i in range(0, len(records), size)]


def assess(run, frozen, probe_off):
    from assess_layer3_hc_readback import assess as check_intervention

    controls = check_intervention(run, frozen)
    result = []
    for rank in (0, 1):
        traced = read_lines(run, f"qsa-family-layer3-rank-{rank}.jsonl")
        width = len(STAGES) + int(any(row["stage"] == "query" for row in traced)) * 4
        panels = groups(traced, width)
        decoder = groups(read_lines(run, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        prior = groups(read_lines(probe_off, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        prior_by_geometry = {block[0]["rows"]: block for block in prior}
        stages = STAGES if width == len(STAGES) else STAGES[:3] + ("query", "key", "value", "gate") + STAGES[3:]
        attention = read_lines(run, f"attention-family-layer3-rank-{rank}.jsonl")
        attention = groups(attention, len(attention) // len(decoder))
        witnesses = []
        for i, (panel, block, family) in enumerate(zip(panels, decoder, attention, strict=True)):
            rows = block[0]["rows"]
            if ([row["stage"] for row in panel] != list(stages)
                    or any((row["rank"], row["layer"], row["rows"]) != (rank, 3, rows) for row in panel)):
                raise ValueError("QSA stage order or owner changed")
            boundary = {row["stage"]: row["history"] for row in family
                        if row["layer"] == 3 and row["stage"] in BOUNDARIES}
            if [panel[j]["history"] for j in (0, -1)] != [boundary.get(name) for name in BOUNDARIES]:
                raise ValueError("QSA probe does not match the model boundary")
            if rows != 2292:
                continue
            control = prior_by_geometry[rows]
            if control != block:
                raise ValueError("mixed probe-on model boundary differs from probe-off")
            changed = {a["stage"]: len(compare_history(a, b, span=2164))
                       for a, b in zip(panels[0], panel, strict=True)}
            if changed["input"]:
                raise ValueError("QSA inputs differ before the first measured operation")
            first = next((stage for stage, count in changed.items() if count), None)
            witnesses.append(dict(sample=i, rows=rows, first_difference=first, changed_blocks=changed))
        if len(witnesses) < 2:
            raise ValueError("missing repeated mixed QSA witness")
        result.append(dict(rank=rank, witnesses=witnesses))
    return {"ranks": result, "intervention": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("probe_off", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.probe_off), indent=2))

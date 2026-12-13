"""Locate QSA divergence for the current dense shared-expert serving witness."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups, STAGES

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
PANEL_STAGES = STAGES[:3] + ("query", "key", "value", "gate") + STAGES[3:]


def assess(run, frozen):
    results = {}
    for lane, waves in (("solo", 3), ("grouped", 3)):
        for wave in range(waves):
            path = Path(lane) / f"{wave}.json"
            if json.loads((run / path).read_bytes()) != json.loads((frozen / path).read_bytes()):
                raise ValueError(f"Observer changed the frozen wire at {path}")
    for rank in (0, 1):
        decoder = f"mixed-boundary-rank-{rank}.jsonl"
        trace = read_lines(run, decoder)
        if len(trace) != 1680 or trace != read_lines(frozen, decoder):
            raise ValueError(f"Observer changed the frozen decoder trace on rank {rank}")
        records = read_lines(run, f"qsa-family-layer3-rank-{rank}.jsonl")
        stages = PANEL_STAGES if any(row["stage"] == "query" for row in records) else STAGES
        panels = groups(records, len(stages))
        boundaries = groups(read_lines(run, f"attention-family-layer3-rank-{rank}.jsonl"), 11)
        witnesses = []
        for wave, (panel, boundary, rows) in enumerate(zip(panels, boundaries, ROWS, strict=True)):
            if [entry["stage"] for entry in panel] != list(stages) or any(
                (entry["rank"], entry["layer"], entry["rows"]) != (rank, 3, rows)
                for entry in panel
            ):
                raise ValueError(f"Invalid QSA ownership or order on rank {rank} wave {wave}")
            by_stage = {entry["stage"]: entry["history"] for entry in boundary}
            if panel[0]["history"] != by_stage["attention-input"] or (
                panel[-1]["history"] != by_stage["attention-output"]
            ):
                raise ValueError(f"QSA probe does not match the decoder on rank {rank} wave {wave}")
            if wave < 4:
                continue
            diffs = {a["stage"]: compare_history(a, b, span=2164)
                     for a, b in zip(panels[0], panel, strict=True)}
            prior = {a["stage"]: compare_history(a, b, span=2164)
                     for a, b in zip(boundaries[0], boundary, strict=True)}
            witnesses.append({
                "attention_family_changed_blocks": {stage: len(blocks) for stage, blocks in prior.items()},
                "first_attention_family_difference": next((stage for stage, blocks in prior.items() if blocks), None),
                "wave": wave,
                "changed_blocks": {stage: len(blocks) for stage, blocks in diffs.items()},
                "changed_input_intervals": diffs["input"],
                "same_input_operation_attribution_admitted": not diffs["input"],
                "first_difference": next((stage for stage, blocks in diffs.items() if blocks), None),
            })
        results[str(rank)] = witnesses
    return {"run": run.name, "frozen": frozen.name, "exact_full_wires": 6,
            "exact_decoder_records_per_rank": 1680, "primary_witnesses": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

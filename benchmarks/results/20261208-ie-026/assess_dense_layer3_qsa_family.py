"""Locate QSA divergence for the current dense shared-expert serving witness."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups, STAGES

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
PANEL_STAGES = STAGES[:3] + ("query", "key", "value", "gate") + STAGES[3:]


def assess(run, frozen, *, intervention=False):
    readback = None
    if intervention:
        from assess_layer3_hc_readback import assess as check_readback

        readback = check_readback(run, frozen)
        for row in readback["focal_wire"]:
            peer = row["peer_vs_frozen"]
            if not all(peer[field] for field in ("exact_tokens", "exact_text", "exact_finish", "exact_top")) or peer["changed_selected"]:
                raise ValueError(f"Peer output changed at wave {row['sample']}")
    results = {}
    for lane, waves in (("solo", 3), ("grouped", 3)):
        for wave in (range(waves) if not intervention else (range(1) if lane == "grouped" else ())):
            path = Path(lane) / f"{wave}.json"
            if json.loads((run / path).read_bytes()) != json.loads((frozen / path).read_bytes()):
                raise ValueError(f"Observer changed the frozen wire at {path}")
    for rank in (0, 1):
        decoder = f"mixed-boundary-rank-{rank}.jsonl"
        trace = read_lines(run, decoder)
        control_trace = read_lines(frozen, decoder)
        if len(trace) != 1680 or len(control_trace) != 1680:
            raise ValueError(f"Incomplete decoder trace on rank {rank}")
        for wave, (live, archived) in enumerate(zip(groups(trace, 280), groups(control_trace, 280),
                                                     strict=True)):
            cutoff = 280
            if intervention and wave != 3:
                cutoff = next(i for i, row in enumerate(live)
                              if (row["layer"], row["stage"]) == (3, "attention-input"))
            if live[:cutoff] != archived[:cutoff]:
                raise ValueError(f"Observer changed the frozen decoder prefix on rank {rank} wave {wave}")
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
        if intervention:
            receipt = read_lines(run, f"hc-up-layer3-attention-unplanned-rank-{rank}.jsonl")
            if receipt != [{"rank": rank, "rows": 2168, "start": 4, "status": "stock-unplanned"}]:
                raise ValueError(f"Wrong-input control was not held out on rank {rank}")
            if any(not row["same_input_operation_attribution_admitted"] for row in witnesses):
                raise ValueError(f"Full QSA input is still unequal on rank {rank}")
        results[str(rank)] = witnesses
    result = {"run": run.name, "frozen": frozen.name, "primary_witnesses": results}
    if intervention:
        result.update(readback=readback, held_out_wire_exact=True,
                      pre_correction_decoder_prefix_exact=True)
    else:
        result.update(exact_full_wires=6, exact_decoder_records_per_rank=1680)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--intervention", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, intervention=args.intervention), indent=2))

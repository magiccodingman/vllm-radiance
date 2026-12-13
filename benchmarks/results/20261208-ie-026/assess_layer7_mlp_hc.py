"""Verify observer fidelity and locate the first layer-seven MLP HC difference."""

import argparse
import json
from pathlib import Path

from assess_layer6_attention_hc import DECOMPOSED, FUSED
from assess_layer7_qkv_candidate import panel
from assess_layer7_qsa_capture import ROWS, compare_history, read_lines


def assess(run, frozen, *, layer=7):
    for lane in ("solo", "grouped"):
        for repeat in range(3):
            relative = Path(lane) / f"{repeat}.json"
            if (run / relative).read_bytes() != (frozen / relative).read_bytes():
                raise ValueError(f"MLP HC observer changed frozen wire {relative}")
    ranks = []
    for rank in (0, 1):
        seams = (f"qsa-family-layer{layer}-rank-{rank}.jsonl", f"layer{layer}-qkv-candidate-rank{rank}.jsonl")
        if layer in (8, 9, 10, 12):
            seams = (f"layer{layer}-mixed-gdn-rank-{rank}.jsonl",
                     f"layer{layer}-gdn-qkvz-intervention-rank-{rank}.jsonl")
        if layer in (9, 10, 12):
            seams += (f"layer{layer - 1}-moe-projection-intervention-rank-{rank}.jsonl",)
        for name in (f"mixed-boundary-rank-{rank}.jsonl", *seams):
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"MLP HC observer changed frozen trace {name}")
        decoder = panel(run, rank, "mixed-boundary", 280)
        panels = []
        for event in read_lines(run, f"mlp-family-layer{layer}-rank-{rank}.jsonl"):
            if event["stage"] in (DECOMPOSED[0], FUSED[0]):
                panels.append([])
            if not panels:
                raise ValueError("MLP HC output preceded input")
            panels[-1].append({key: value for key, value in event.items() if key != "replay"})
        waves = []
        for wave, (records, boundaries, rows) in enumerate(zip(panels, decoder, ROWS, strict=True)):
            stages = tuple(record["stage"] for record in records)
            if (stages not in (DECOMPOSED, FUSED) or any(
                (record["layer"], record["rank"], record["rows"]) != (layer, rank, rows) for record in records
            )):
                raise ValueError("MLP HC stage order, rank, or geometry changed")
            by_stage = {event["stage"]: event for event in records}
            if stages == DECOMPOSED:
                output = next(row for row in boundaries if (row["layer"], row["stage"]) == (layer, "mlp-input"))
                if output["history"] != by_stage["combine-output"]["history"]:
                    raise ValueError("MLP HC output differs from the frozen decoder boundary")
            changes = {event["stage"]: len(compare_history(event, by_stage[event["stage"]], span=2164))
                       for event in panels[0] if event["stage"] in by_stage}
            waves.append({"wave": wave, "rows": rows, "path": "fused" if stages == FUSED else "decomposed",
                          "changed_blocks": changes,
                          "first_difference": next((stage for stage, count in changes.items() if count), None)})
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("MLP HC trace was not repeatable within geometry")
        ranks.append({"rank": rank, "waves": waves})
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--layer", type=int, choices=(7, 8, 9, 10, 11, 12), default=7)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, layer=args.layer), indent=2))

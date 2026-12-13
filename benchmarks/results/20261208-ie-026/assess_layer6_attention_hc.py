"""Locate the first divergent layer-six attention HyperConnection stage."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer6_attention_history import assess as assess_attention
from dense_layer2_moe_capture import ROWS


OPERANDS = ("entry", "pending-output", "pending-injection")
DECOMPOSED = ("combine-combined", "combine-normalized", "combine-down",
              "combine-silu", "combine-up", "combine-output")
FUSED = ("combine-fused-route",)


def assess(run, frozen):
    proof = assess_attention(run, frozen)
    for rank, result in enumerate(proof["ranks"]):
        panels = []
        for record in read_lines(run, f"attention-family-layer6-rank-{rank}.jsonl"):
            if record["stage"] == "entry":
                panels.append([])
            panel = panels[-1]
            wave = len(panels) - 1
            if wave >= len(ROWS) or (record["layer"], record["rank"], record["rows"]) != (6, rank, ROWS[wave]):
                raise ValueError("layer-six HC trace has unexpected rank, layer, or geometry")
            panel.append(record)
        if len(panels) != len(ROWS):
            raise ValueError("incomplete layer-six HC trace")
        layouts = [tuple(record["stage"] for record in panel) for panel in panels]
        if any(layout not in (OPERANDS + DECOMPOSED, OPERANDS + FUSED) for layout in layouts):
            raise ValueError(f"unexpected layer-six HC stage order: {layouts!r}")
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("layer-six HC trace was not repeatable within geometry")
        result["hc_waves"] = []
        for wave, panel in enumerate(panels):
            by_stage = {record["stage"]: record for record in panel}
            changed = {record["stage"]: compare_history(record, by_stage[record["stage"]], span=2164)
                       for record in panels[0] if record["stage"] in by_stage}
            result["hc_waves"].append({
                "wave": wave,
                "path": "fused" if layouts[wave][-1] == FUSED[-1] else "decomposed",
                "changed_ranges_vs_solo": changed,
                "first_observed_difference": next((stage for stage, ranges in changed.items() if ranges), None),
            })
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

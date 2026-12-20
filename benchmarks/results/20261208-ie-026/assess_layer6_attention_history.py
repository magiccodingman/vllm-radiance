"""Verify passive layer-six history capture and locate the first differing boundary."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from dense_layer2_moe_capture import ROWS


STAGES = ("entry", "attention-input", "attention-output")


def assess(run, frozen):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            name = Path(arm) / f"{repeat}.json"
            if (run / name).read_bytes() != (frozen / name).read_bytes():
                raise ValueError(f"layer-six observer changed frozen wire at {name}")
    ranks = []
    for rank in (0, 1):
        for wave in (4, 5):
            path = Path("observations") / f"layer5-weight-substitution-rank{rank}-wave{wave}.json"
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError("layer-five native-weight readback changed")
        for stem in ("layer5-moe", "layer5-moe-projection-intervention"):
            name = f"{stem}-rank-{rank}.jsonl"
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError("layer-five MoE readbacks changed")
        name = f"mixed-boundary-rank-{rank}.jsonl"
        live, control = (groups(read_lines(root, name), 280) for root in (run, frozen))
        panels = []
        for wave, (current, prior, rows) in enumerate(zip(live, control, ROWS, strict=True)):
            captured = {}
            for observed, expected in zip(current, prior, strict=True):
                record = dict(observed)
                if (record["rank"], record["rows"]) != (rank, rows):
                    raise ValueError(f"decoder identity or geometry changed at wave {wave}")
                if record["layer"] == 6 and record["stage"] in STAGES:
                    stage = record["stage"]
                    if stage in captured or "history" in expected:
                        raise ValueError("unexpected layer-six capture scope")
                    captured[stage] = observed
                    record.pop("history")
                if record != expected:
                    raise ValueError("layer-six observer changed a sampled decoder record")
            if tuple(captured) != STAGES:
                raise ValueError(f"incomplete layer-six attention history at wave {wave}")
            panels.append(captured)
        comparisons = [{stage: compare_history(panels[0][stage], panel[stage], span=2164)
                        for stage in STAGES} for panel in panels]
        if comparisons[1] != comparisons[0] or comparisons[2] != comparisons[0]:
            raise ValueError("layer-six solo history changed across controls")
        if panels[4] != panels[5]:
            raise ValueError("layer-six grouped history changed across matched repeats")
        ranks.append({"rank": rank, "waves": comparisons})
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

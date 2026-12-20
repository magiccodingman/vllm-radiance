"""Verify the passive observer and locate the next complete-history difference."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from dense_layer2_moe_capture import ROWS


STAGES = ("entry", "attention-input", "attention-output", "mlp-hc-residual",
          "mlp-hc-injection", "mlp-input", "mlp-output")
BOUNDARIES = tuple((layer, stage) for layer in (6, 7) for stage in STAGES)


def assess(run, frozen):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            name = Path(arm) / f"{repeat}.json"
            if (run / name).read_bytes() != (frozen / name).read_bytes():
                raise ValueError(f"full-history observer changed frozen response {name}")
    ranks = []
    for rank in (0, 1):
        for stem in ("layer6-gdn-qkvz-intervention", "layer6-mixed-gdn"):
            name = f"{stem}-rank-{rank}.jsonl"
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"full-history observer changed the preceding GDN evidence: {name}")
        name = f"mixed-boundary-rank-{rank}.jsonl"
        live, control = (groups(read_lines(root, name), 280) for root in (run, frozen))
        panels = []
        for wave, (current, prior, rows) in enumerate(zip(live, control, ROWS, strict=True)):
            selected = {}
            for observed, expected in zip(current, prior, strict=True):
                if (observed["rank"], observed["rows"]) != (rank, rows):
                    raise ValueError("decoder trace rank or geometry changed")
                key = observed["layer"], observed["stage"]
                record = dict(observed)
                if key in BOUNDARIES:
                    if key in selected or "history" not in record:
                        raise ValueError("missing or repeated decoder boundary history")
                    selected[key] = observed
                    if "history" not in expected:
                        record.pop("history")
                if record != expected:
                    raise ValueError(f"frozen decoder evidence changed in wave {wave} at {key}")
            if tuple(selected) != BOUNDARIES:
                raise ValueError("decoder boundary coverage changed")
            panels.append(selected)
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("decoder boundary history did not repeat within geometry")
        waves = []
        for wave, panel in enumerate(panels):
            ranges = {f"{layer}:{stage}": compare_history(panels[0][layer, stage], row, span=2164)
                      for (layer, stage), row in panel.items()}
            first = next((key for key, changes in ranges.items() if changes), None)
            waves.append({"wave": wave, "rows": ROWS[wave], "first_difference": first,
                          "first_changed_ranges": ranges[first] if first else [],
                          "changed_blocks": {key: len(value) for key, value in ranges.items()}})
        ranks.append({"rank": rank, "waves": waves})
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

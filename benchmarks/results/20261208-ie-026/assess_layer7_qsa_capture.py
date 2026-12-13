"""Verify the matched layer-seven QSA witness without changing runtime dispatch."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from dense_layer2_moe_capture import ROWS


FUSED = ("input", "raw-qkv", "effective-qkv", "attention-result", "projection-input", "projection-output")
DECOMPOSED = FUSED[:3] + ("query", "key", "value", "gate") + FUSED[3:]


def assess(run, frozen):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError(f"QSA observer changed the frozen response {path}")
    ranks = []
    for rank in (0, 1):
        for stem in ("mixed-boundary", "qsa-family-layer3", "layer6-mixed-gdn",
                     "layer6-gdn-qkvz-intervention", "layer6-moe"):
            name = f"{stem}-rank-{rank}.jsonl"
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"QSA observer changed frozen trace {name}")
        outer = groups(read_lines(run, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        events = read_lines(run, f"qsa-family-layer7-rank-{rank}.jsonl")
        panels = []
        for event in events:
            if event["stage"] == "input":
                panels.append([])
            if not panels:
                raise ValueError("QSA output preceded input")
            panels[-1].append(event)
        summary = []
        for wave, (panel, decoder, rows) in enumerate(zip(panels, outer, ROWS, strict=True)):
            stages = tuple(event["stage"] for event in panel)
            if (stages not in (FUSED, DECOMPOSED)
                    or any((event["layer"], event["rank"], event["rows"]) != (7, rank, rows) for event in panel)):
                raise ValueError("QSA geometry, rank or stage order changed")
            for inner, outer_stage in ((panel[0], "attention-input"), (panel[-1], "attention-output")):
                boundary = next(x for x in decoder if (x["layer"], x["stage"]) == (7, outer_stage))
                if inner["history"] != boundary["history"]:
                    raise ValueError("QSA internal trace differs from the authenticated external boundary")
            if panel[1]["history"] != panel[2]["history"]:
                raise ValueError("raw layer-seven QKV was unexpectedly modified")
            solo = {event["stage"]: event for event in panels[0]}
            changes = {event["stage"]: len(compare_history(solo[event["stage"]], event, span=2164))
                       for event in panel if event["stage"] in solo}
            if wave in (4, 5) and changes["input"]:
                raise ValueError("matched QSA inputs diverged")
            summary.append({"wave": wave, "rows": rows,
                            "path": "fused" if stages == FUSED else "decomposed",
                            "changed_blocks": changes,
                            "first_difference": next((stage for stage, count in changes.items() if count), None)})
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("within-geometry QSA trace changed")
        ranks.append({"rank": rank, "waves": summary})
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))

"""Locate the first layer-five GDN difference with candidate probe-off controls."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from assess_layer5_staged_live import SCHEDULE

STAGES = ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")


def assess(run, reference):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (run / path).read_bytes() != (reference / path).read_bytes():
                raise ValueError(f"GDN observer changed the probe-off wire: {path}")
    result = []
    for rank in (0, 1):
        decoder = f"mixed-boundary-rank-{rank}.jsonl"
        live = read_lines(run, decoder)
        if live != read_lines(reference, decoder):
            raise ValueError(f"GDN observer changed the decoder trace on rank {rank}")
        layers = groups(live, 280)
        events = read_lines(run, f"layer5-mixed-gdn-rank-{rank}.jsonl")
        starts = [index for index, event in enumerate(events) if event["stage"] == "input"]
        if len(starts) != len(SCHEDULE) or starts[0] != 0:
            raise ValueError("incomplete GDN wave coverage")
        panels = [events[left:right] for left, right in zip(starts, starts[1:] + [len(events)], strict=True)]
        solo = {row["stage"]: row for row in panels[0]}
        summaries = []
        for wave, ((rows, _), panel, trace) in enumerate(zip(SCHEDULE, panels, layers, strict=True)):
            # The short-peer convolution surface omits the peer rows and
            # cannot pass the existing full-packed-row observer.
            missing = ("post-conv",) if rows == 2168 else ()
            expected = tuple(stage for stage in STAGES if stage not in missing)
            if (tuple(row["stage"] for row in panel) != expected
                    or any((row["rank"], row["rows"]) != (rank, rows) for row in panel)):
                raise ValueError("GDN tap order or ownership changed")
            if any((row["rank"], row["rows"]) != (rank, rows) for row in trace):
                raise ValueError("decoder trace ownership changed")
            input_row = next(row for row in trace
                             if (row["layer"], row["stage"]) == (5, "attention-input"))
            if input_row["history"] != panel[0]["history"]:
                raise ValueError("GDN input and decoder attention-input differ")
            changes = {row["stage"]: len(compare_history(solo[row["stage"]], row, span=2164))
                       for row in panel}
            if wave in (4, 5) and changes["input"]:
                raise ValueError("matched mixed GDN input diverged")
            summaries.append({"wave": wave, "rows": rows, "changes": changes, "unobserved": missing,
                              "first_difference": next((key for key, value in changes.items() if value), None)})
        result.append({"rank": rank, "waves": summaries})
    return {"run": run.name, "probe_off": reference.name, "exact_probe_off_wires": 6,
            "exact_decoder_traces": 2, "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.reference), indent=2))

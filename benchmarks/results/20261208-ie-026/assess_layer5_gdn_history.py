"""Locate the first layer-five GDN difference with candidate probe-off controls."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from assess_layer5_staged_live import SCHEDULE

STAGES = ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")


def assess(run, reference, *, layer=5, retain_qkvz=False):
    if layer not in (5, 6, 8, 9, 10, 12):
        raise ValueError("unsupported GDN history layer")
    if retain_qkvz:
        from verify_layer0_moe_operands import verify_operand
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (run / path).read_bytes() != (reference / path).read_bytes():
                raise ValueError(f"GDN observer changed the probe-off wire: {path}")
    result = []
    for rank in (0, 1):
        if layer == 8:
            for leaf in (f"layer7-moe-rank-{rank}.jsonl",
                         f"layer7-moe-projection-intervention-rank-{rank}.jsonl",
                         f"attention-family-layer8-rank-{rank}.jsonl"):
                if read_lines(run, leaf) != read_lines(reference, leaf):
                    raise ValueError("GDN observer changed the preceding numerical witness")
        if layer == 12:
            for stem in ("layer11-moe", "layer11-moe-projection-intervention",
                         "qsa-family-layer11", "attention-family-layer12"):
                leaf = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, leaf) != read_lines(reference, leaf):
                    raise ValueError("layer-twelve GDN probe changed a frozen upstream trace")
        decoder = f"mixed-boundary-rank-{rank}.jsonl"
        live = read_lines(run, decoder)
        probe_off = read_lines(reference, decoder)
        comparable = live
        if layer == 9:
            for leaf in (f"layer8-moe-rank-{rank}.jsonl",
                         f"layer8-moe-projection-intervention-rank-{rank}.jsonl",
                         f"layer8-mixed-gdn-rank-{rank}.jsonl"):
                if read_lines(run, leaf) != read_lines(reference, leaf):
                    raise ValueError("GDN observer changed the preceding numerical witness")
            if not retain_qkvz:
                comparable = [
                    {key: value for key, value in row.items() if key != "history"}
                    if row["layer"] == 9 and row["stage"] in ("attention-input", "attention-output")
                    else row for row in live
                ]
        if layer == 10:
            for stem in ("layer9-moe", "layer9-moe-projection-intervention",
                         "layer9-mixed-gdn", "layer9-gdn-qkvz-intervention"):
                trace = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, trace) != read_lines(reference, trace):
                    raise ValueError("layer-ten observer changed preceding layer-nine evidence")
            if not retain_qkvz:
                comparable = [
                    {key: value for key, value in row.items() if key != "history"}
                    if row["layer"] == 10 else row for row in live
                ]
        if comparable != probe_off:
            raise ValueError(f"GDN observer changed the decoder trace on rank {rank}")
        layers = groups(live, 280)
        events = read_lines(run, f"layer{layer}-mixed-gdn-rank-{rank}.jsonl")
        if layer in (9, 10, 12) and retain_qkvz:
            raw_free = [{key: value for key, value in row.items() if key not in ("operand", "focal_start")}
                        for row in events]
            if raw_free != read_lines(reference, f"layer{layer}-mixed-gdn-rank-{rank}.jsonl"):
                raise ValueError("QKVZ operand retention changed the passive GDN trace")
        starts = [index for index, event in enumerate(events) if event["stage"] == "input"]
        if len(starts) != len(SCHEDULE) or starts[0] != 0:
            raise ValueError("incomplete GDN wave coverage")
        panels = [events[left:right] for left, right in zip(starts, starts[1:] + [len(events)], strict=True)]
        solo = {row["stage"]: row for row in panels[0]}
        summaries = []
        for wave, ((rows, start), panel, trace) in enumerate(zip(SCHEDULE, panels, layers, strict=True)):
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
                             if (row["layer"], row["stage"]) == (layer, "attention-input"))
            if input_row["history"] != panel[0]["history"]:
                raise ValueError("GDN input and decoder attention-input differ")
            changes = {row["stage"]: len(compare_history(solo[row["stage"]], row, span=2164))
                       for row in panel}
            if (layer not in (9, 10) or retain_qkvz) and wave in (4, 5) and changes["input"]:
                raise ValueError("matched mixed GDN input diverged")
            summary = {"wave": wave, "rows": rows, "changes": changes, "unobserved": missing,
                       "first_difference": next((key for key, value in changes.items() if value), None)}
            if retain_qkvz:
                operand = panel[0]
                if operand["focal_start"] != start or operand["row_shape"] != [2048]:
                    raise ValueError("packed GDN operand geometry changed")
                summary["packed_input"] = verify_operand(run, rank, wave, operand, prefix=f"layer{layer}-gdn")
            summaries.append(summary)
        rank_summary = {"rank": rank, "waves": summaries}
        if retain_qkvz:
            path = run / "observations" / f"layer{layer}-gdn-weight-qkvz-rank-{rank}.json"
            if path.is_symlink() or path.stat().st_mode & 0o077 or not 0 < path.stat().st_size <= 4096:
                raise ValueError("invalid native GDN weight custody")
            weight = json.loads(path.read_bytes())
            if ((weight["rank"], weight["layer"], weight["stage"], weight["shape"], weight["dtype"])
                    != (rank, layer, "qkvz", [6144, 2048], "torch.bfloat16")
                    or weight["stride"] not in ([2048, 1], [1, 6144])):
                raise ValueError("native GDN weight descriptor changed")
            rank_summary["weight"] = weight
        result.append(rank_summary)
    return {"run": run.name, "probe_off": reference.name, "exact_probe_off_wires": 6,
            "exact_decoder_traces": 2, "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 6, 8, 9, 10, 12), default=5)
    parser.add_argument("--retain-qkvz", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.reference, layer=args.layer, retain_qkvz=args.retain_qkvz), indent=2))

"""Compare layer-four GDN stages after checking the probe-off decoder boundaries."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups


def assess(run, frozen, *, intervention=False, qkvz=False, dense=False):
    if dense and (run / "grouped/0.json").read_bytes() != (frozen / "grouped/0.json").read_bytes():
        raise ValueError("Dense layer-four short-peer wire changed")
    result = []
    for rank in (0, 1):
        decoder_name = f"mixed-boundary-rank-{rank}.jsonl"
        decoder = groups(read_lines(run, decoder_name), 280)
        control = groups(read_lines(frozen, decoder_name), 280)
        reference = {block[0]["rows"]: block for block in control}
        if dense and (len(decoder) != 6 or len(control) != 6 or decoder[3] != control[3]):
            raise ValueError("Dense layer-four short-peer decoder trace changed")
        events = read_lines(run, f"layer4-mixed-gdn-rank-{rank}.jsonl")
        starts = [i for i, event in enumerate(events) if event["stage"] == "input"]
        if len(starts) != len(decoder) or starts[0] != 0:
            raise ValueError("incomplete GDN stage coverage")
        panels = [events[first:stop] for first, stop in zip(starts, starts[1:] + [len(events)], strict=True)]
        expected = ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")
        receipts = []
        if intervention:
            name = f"hc-up-layer4-attention-plan-rank-{rank}.json"
            plan = json.loads((run / "observations" / name).read_text())
            arms = {arm["rows"]: arm for arm in plan["full_intervention_plan"]}
            receipts = read_lines(run, f"hc-up-layer4-attention-intervention-rank-{rank}.jsonl")
            expected_receipts = []
            for block in decoder:
                rows = block[0]["rows"]
                if rows == 2168:
                    continue
                arm = arms[rows]
                expected_receipts.append(dict(
                    rank=rank, rows=rows, start=arm["start"], updated_words=len(arm["updates"]),
                    stock_gate_sha256=arm["gate_sha256"], canonical_gate_sha256=arm["expected_gate_sha256"],
                ))
            if plan["rank"] != rank or receipts != expected_receipts:
                raise ValueError("layer-four HC readback differs from its sealed plan")
        qkvz_receipts = []
        if qkvz and dense:
            raw = ("input", "qkvz", "ba")
            archived = [row for row in read_lines(frozen, f"layer4-mixed-gdn-rank-{rank}.jsonl")
                        if row["stage"] in raw]
            observed = [row for row in events if row["stage"] in raw]
            comparable = [{k: value for k, value in row.items() if k not in ("operand", "focal_start")}
                          for row in archived]
            if len(comparable) != 18 or observed != comparable:
                raise ValueError("Dense QKVZ stock projections or inputs changed before substitution")
        if qkvz:
            name = f"layer4-gdn-qkvz-plan-rank-{rank}.json"
            plan = json.loads((run / "observations" / name).read_text())
            qkvz_receipts = read_lines(run, f"layer4-gdn-qkvz-intervention-rank-{rank}.jsonl")
            expected_geometry = [cell[0]["rows"] for cell in decoder if cell[0]["rows"] in (2164, 2292)]
            if plan["rank"] != rank or [row["rows"] for row in qkvz_receipts] != expected_geometry:
                raise ValueError("QKVZ readback geometry or rank mismatch")
            for row in qkvz_receipts:
                if (row["rank"] != rank or row["start"] != row["rows"] - 2164
                        or row["canonical_focal_sha256"] != plan["canonical_focal_sha256"]
                        or not 0 < row["planned_workspace_bytes"] <= 128 * 1024**2):
                    raise ValueError("QKVZ readback differs from sealed plan")
        witnesses = []
        for sample, (block, stages) in enumerate(zip(decoder, panels, strict=True)):
            rows = block[0]["rows"]
            if any(row["rank"] != rank or row["rows"] != rows for row in stages):
                raise ValueError("GDN stage ownership mismatch")
            if rows != 2292:
                continue
            baseline = control[sample] if dense else reference[rows]
            for a, b in zip(baseline, block, strict=True):
                if a["layer"] == 4 and a["stage"] in ("attention-input", "attention-output") and "history" not in a:
                    b = {key: value for key, value in b.items() if key != "history"}
                if (intervention and (a["layer"], a["stage"]) == (4, "attention-input")
                        or qkvz and (a["layer"], a["stage"]) == (4, "attention-output")):
                    break
                if a != b:
                    raise ValueError("observed decoder boundary differs from probe-off")
            if any(tuple(row["stage"] for row in panel) != expected for panel in (panels[0], stages)):
                raise ValueError("matched GDN stage order differs")
            changes = {a["stage"]: len(compare_history(a, b, span=2164))
                       for a, b in zip(panels[0], stages, strict=True)}
            left_input, right_input = (
                next(event for event in cell if (event["layer"], event["stage"]) == (4, "attention-input"))
                for cell in (decoder[0], block)
            )
            model_input_changes = len(compare_history(left_input, right_input, span=2164))
            if model_input_changes != changes["input"]:
                raise ValueError("GDN operand differs from the model attention input")
            if dense and intervention and changes["input"]:
                raise ValueError("Dense layer-four HC correction did not align full GDN input")
            if len(changes) != len(expected):
                raise ValueError("GDN stage sequence differs")
            first = next((stage for stage, count in changes.items()
                          if count and (not qkvz or stage != "qkvz")), None)
            later = {}
            if qkvz:
                for a, b in zip(decoder[0], block, strict=True):
                    if (a["layer"], a["stage"]) != (b["layer"], b["stage"]):
                        raise ValueError("decoder boundary sequence differs across placements")
                    if a["layer"] >= 4 and "history" in a and "history" in b:
                        later[f'{a["layer"]}:{a["stage"]}'] = len(compare_history(a, b, span=2164))
            witnesses.append(dict(sample=sample, rows=rows, first_difference=first,
                                  changed_blocks=changes, decoder_changed_blocks=later))
        if len(witnesses) < 2:
            raise ValueError("missing repeated mixed GDN witness")
        result.append(dict(rank=rank, witnesses=witnesses, hc_readback=receipts, qkvz_readback=qkvz_receipts))
    if not qkvz and not dense:
        return result
    from assess_grouped_wire import comparisons

    samples = [witness["sample"] for witness in result[0]["witnesses"]]
    if samples != [witness["sample"] for witness in result[1]["witnesses"]]:
        raise ValueError("matched samples differ across ranks")
    solo = json.loads((run / "solo/0.json").read_text())["focal"]
    wire = []
    for sample in samples:
        leaf = Path("grouped") / f"{sample - 3}.json"
        actual = json.loads((run / leaf).read_text())
        prior = json.loads((frozen / leaf).read_text())
        wire.append(dict(sample=sample, focal=comparisons([(solo, actual["focal"])])[0],
                         peer=comparisons([(prior["peer"], actual["peer"])])[0]))
    if dense:
        for row in wire:
            peer = row["peer"]
            if peer["changed_selected"] or not all(
                peer[key] for key in ("exact_tokens", "exact_text", "exact_finish", "exact_top")
            ):
                raise ValueError(f"Dense layer-four peer response changed in wave {row['sample']}")
    return {"ranks": result, "wire": wire}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hc-intervention", action="store_true")
    mode.add_argument("--qkvz-intervention", action="store_true")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, intervention=args.hc_intervention, qkvz=args.qkvz_intervention, dense=args.dense), indent=2))

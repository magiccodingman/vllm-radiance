"""Compare layer-four GDN stages after checking the probe-off decoder boundaries."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups


def assess(run, frozen, *, intervention=False):
    result = []
    for rank in (0, 1):
        decoder_name = f"mixed-boundary-rank-{rank}.jsonl"
        decoder = groups(read_lines(run, decoder_name), 280)
        reference = {block[0]["rows"]: block
                     for block in groups(read_lines(frozen, decoder_name), 280)}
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
        witnesses = []
        for sample, (block, stages) in enumerate(zip(decoder, panels, strict=True)):
            rows = block[0]["rows"]
            if any(row["rank"] != rank or row["rows"] != rows for row in stages):
                raise ValueError("GDN stage ownership mismatch")
            if rows != 2292:
                continue
            baseline = reference[rows]
            for a, b in zip(baseline, block, strict=True):
                if a["layer"] == 4 and a["stage"] in ("attention-input", "attention-output"):
                    b = {key: value for key, value in b.items() if key != "history"}
                if intervention and (a["layer"], a["stage"]) == (4, "attention-input"):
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
            if len(changes) != len(expected):
                raise ValueError("GDN stage sequence differs")
            first = next((stage for stage, count in changes.items() if count), None)
            witnesses.append(dict(sample=sample, rows=rows, first_difference=first, changed_blocks=changes))
        if len(witnesses) < 2:
            raise ValueError("missing repeated mixed GDN witness")
        result.append(dict(rank=rank, witnesses=witnesses, hc_readback=receipts))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--hc-intervention", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, intervention=args.hc_intervention), indent=2))

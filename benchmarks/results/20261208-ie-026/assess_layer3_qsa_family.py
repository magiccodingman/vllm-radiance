"""Locate the first QSA difference after checking sealed input and probe fidelity."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines


STAGES = (
    "input", "raw-qkv", "effective-qkv", "attention-result",
    "projection-input", "projection-output",
)
BOUNDARIES = ("attention-input", "attention-output")


def groups(records, size):
    if not records or len(records) % size:
        raise ValueError("incomplete boundary capture")
    return [records[i:i + size] for i in range(0, len(records), size)]


def assess(run, frozen, probe_off, *, qkv_intervention=False):
    from assess_layer3_hc_readback import assess as check_intervention

    controls = check_intervention(run, frozen)
    result = []
    for rank in (0, 1):
        traced = read_lines(run, f"qsa-family-layer3-rank-{rank}.jsonl")
        width = len(STAGES) + int(any(row["stage"] == "query" for row in traced)) * 4
        panels = groups(traced, width)
        decoder = groups(read_lines(run, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        prior = groups(read_lines(probe_off, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        prior_by_geometry = {block[0]["rows"]: block for block in prior}
        qkv_control = {}
        receipts = []
        if qkv_intervention:
            qkv_records = read_lines(probe_off, f"qsa-family-layer3-rank-{rank}.jsonl")
            qkv_control = {panel[0]["rows"]: panel for panel in groups(qkv_records, width)}
            receipts = read_lines(run, f"layer3-qkv-intervention-rank{rank}.jsonl")
            expected_rows = [block[0]["rows"] for block in decoder if block[0]["rows"] in (2164, 2292)]
            if [receipt["rows"] for receipt in receipts] != expected_rows:
                raise ValueError("QKV intervention did not cover the sealed geometries")
            for receipt in receipts:
                rows = receipt["rows"]
                plan_name = f"layer3-qkv-plan-rank{rank}-m{rows}.json"
                plan = json.loads((run / "observations" / plan_name).read_text())
                if (receipt["rank"], receipt["start"], receipt["canonical_sha256"]) != (
                        rank, plan["focal_start"], plan["canonical_sha256"]):
                    raise ValueError("live QKV readback differs from the canonical plan")
                if bool(receipt["peer_sha256"]) != (rows == 2292):
                    raise ValueError("QKV peer readback is missing")
        stages = STAGES if width == len(STAGES) else STAGES[:3] + ("query", "key", "value", "gate") + STAGES[3:]
        attention = read_lines(run, f"attention-family-layer3-rank-{rank}.jsonl")
        attention = groups(attention, len(attention) // len(decoder))
        witnesses = []
        for i, (panel, block, family) in enumerate(zip(panels, decoder, attention, strict=True)):
            rows = block[0]["rows"]
            if ([row["stage"] for row in panel] != list(stages)
                    or any((row["rank"], row["layer"], row["rows"]) != (rank, 3, rows) for row in panel)):
                raise ValueError("QSA stage order or owner changed")
            boundary = {row["stage"]: row["history"] for row in family
                        if row["layer"] == 3 and row["stage"] in BOUNDARIES}
            if [panel[j]["history"] for j in (0, -1)] != [boundary.get(name) for name in BOUNDARIES]:
                raise ValueError("QSA probe does not match the model boundary")
            if rows != 2292:
                continue
            control = prior_by_geometry[rows]
            if qkv_intervention:
                cutoff = next(j for j, event in enumerate(block)
                              if (event["layer"], event["stage"]) == (3, "attention-output"))
                if control[:cutoff] != block[:cutoff] or qkv_control[rows][:2] != panel[:2]:
                    raise ValueError("QKV pre-intervention model boundary differs from control")
            elif control != block:
                raise ValueError("mixed probe-on model boundary differs from probe-off")
            changed = {a["stage"]: len(compare_history(a, b, span=2164))
                       for a, b in zip(panels[0], panel, strict=True)}
            if changed["input"]:
                raise ValueError("QSA inputs differ before the first measured operation")
            if qkv_intervention and changed["effective-qkv"]:
                raise ValueError("canonical effective QKV differs by placement")
            downstream = STAGES[3:] if qkv_intervention else stages
            first = next((stage for stage in downstream if changed[stage]), None)
            later = []
            if qkv_intervention:
                for a, b in zip(decoder[0], block, strict=True):
                    if (a["layer"], a["stage"]) != (b["layer"], b["stage"]):
                        raise ValueError("decoder boundary sequence differs across placements")
                    if (a["layer"] > 3 or (a["layer"] == 3 and a["stage"] in ("mlp-input", "mlp-output", "exit"))) and (
                            a["row_sha256"] != b["row_sha256"] or a.get("history") != b.get("history")):
                        later.append({"layer": a["layer"], "stage": a["stage"]})
            witnesses.append(dict(sample=i, rows=rows, first_difference=first, changed_blocks=changed,
                                  first_later_decoder_difference=later[0] if later else None))
        if len(witnesses) < 2:
            raise ValueError("missing repeated mixed QSA witness")
        result.append(dict(rank=rank, witnesses=witnesses, qkv_readback=receipts))
    return {"ranks": result, "intervention": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("probe_off", type=Path)
    parser.add_argument("--qkv-intervention", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.probe_off, qkv_intervention=args.qkv_intervention), indent=2))

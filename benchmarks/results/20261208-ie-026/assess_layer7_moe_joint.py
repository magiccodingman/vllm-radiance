"""Verify rank-local joint MoE intervention receipts and serving fidelity."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from assess_layer5_staged_live import SCHEDULE, compare_wires

SITES = ("router", "shared-down_proj", "shared-gate")


def moe_waves(root, rank, layer):
    waves, current = [], {}
    for row in read_lines(root, f"layer{layer}-moe-rank-{rank}.jsonl"):
        if row["stage"] in current:
            raise ValueError("duplicate MoE stage")
        current[row["stage"]] = row
        if row["stage"] == "final-output":
            waves.append(current)
            current = {}
    if current or len(waves) != len(SCHEDULE):
        raise ValueError("incomplete joint MoE trace")
    return waves


def assess(run, frozen, mode, *, layer=7):
    if layer not in (7, 8, 9, 10, 11, 12):
        raise ValueError("unsupported joint MoE trace layer")
    sites = SITES[:2] if layer in (8, 10, 12) else SITES
    marked = tuple((rows, start, site) for rows, start in SCHEDULE if rows != 2168 for site in sites)
    preceding_traces = (
        (f"qsa-family-layer{layer}-rank-{{rank}}.jsonl", f"layer{layer}-qkv-candidate-rank{{rank}}.jsonl")
        if layer in (7, 11) else
        (f"layer{layer}-mixed-gdn-rank-{{rank}}.jsonl", f"layer{layer}-gdn-qkvz-intervention-rank-{{rank}}.jsonl")
    )
    wires = compare_wires(run, frozen, mode)
    ranks = []
    for rank in (0, 1):
        for name in preceding_traces:
            trace = name.format(rank=rank)
            if read_lines(run, trace) != read_lines(frozen, trace):
                raise ValueError("joint MoE test changed the preceding attention witness")
        receipts = read_lines(run, f"layer{layer}-moe-projection-intervention-rank-{rank}.jsonl")
        if tuple((event["rows"], event["start"], event["stage"]) for event in receipts) != marked:
            raise ValueError("joint MoE readbacks do not match the frozen schedule")
        plan = json.loads((run / "observations" / f"layer{layer}-moe-projection-plan-rank-{rank}.json").read_bytes())
        entries = {entry["site"]: entry for entry in plan["sites"]}
        if plan["rank"] != rank or set(entries) != set(sites) or len(entries) != len(plan["sites"]):
            raise ValueError("joint MoE plan rank or site inventory changed")
        for event in receipts:
            entry = entries[event["stage"]]
            reference, = (item for item in entry["full_intervention_plan"] if item["rows"] == event["rows"])
            stock = reference["gate_sha256"]
            exact = reference["expected_gate_sha256"]
            if (event["rank"] != rank or event["mode"] != mode
                    or event["weight_sha256"] != entry["weight_sha256"]
                    or event["updated_words"] != len(reference["updates"])
                    or event["stock_output_sha256"] != stock or event["canonical_output_sha256"] != exact
                    or event["live_output_sha256"] != (stock if mode == "noop" else exact)
                    or bool(event["peer_sha256"]) != bool(event["start"])):
                raise ValueError("joint MoE receipt differs from the sealed exact plan")

        current = moe_waves(run, rank, layer)
        baseline = moe_waves(frozen, rank, layer)
        decoders = groups(read_lines(run, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        old_decoders = groups(read_lines(frozen, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        result = []
        for wave, (trial, old, decoder, old_decoder) in enumerate(zip(
            current, baseline, decoders, old_decoders, strict=True
        )):
            rows, _ = SCHEDULE[wave]
            for site in sites:
                if trial[site]["history"] != old[site]["history"]:
                    raise ValueError("joint trial changed a raw projection before substitution")
            stop = next(i for i, record in enumerate(decoder)
                        if (record["layer"], record["stage"]) == (layer, "mlp-output"))
            if decoder[:stop] != old_decoder[:stop]:
                raise ValueError("joint trial changed a decoder boundary before MoE output")
            if mode == "noop" or rows == 2168:
                historical = {key: item for key, item in old.items() if not key.endswith("-input")}
                existing = {key: item for key, item in trial.items() if not key.endswith("-effective")}
                if existing != historical or decoder != old_decoder:
                    raise ValueError("no-op or short-peer control changed its MoE or decoder history")
                if any(trial[site + "-effective"]["history"] != trial[site]["history"] for site in sites):
                    raise ValueError("no-op or short-peer projection changed effective output")
            stages = (*[site + "-effective" for site in sites], "shared-output", "experts-output", "final-output")
            deltas = {site: len(compare_history(current[0][site], trial[site], span=2164)) for site in stages}
            if mode == "candidate" and wave in (4, 5) and any(deltas[site + "-effective"] for site in sites):
                raise ValueError("joint candidate did not equalize the effective projections")
            result.append({"wave": wave, "rows": rows, "changed_blocks_vs_solo": deltas,
                           "first_remaining_decoder_sample": next(
                               (f'{b["layer"]}:{b["stage"]}' for a, b in zip(decoders[0], decoder, strict=True)
                                if a["row_sha256"] != b["row_sha256"] or a.get("history") != b.get("history")),
                               None)})
        ranks.append({"rank": rank, "readbacks": len(receipts), "waves": result})
    return {"run": run.name, "frozen": frozen.name, "mode": mode, "wires": wires, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("mode", choices=("noop", "candidate"))
    parser.add_argument("--layer", type=int, choices=(7, 8, 9, 10, 11, 12), default=7)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.mode, layer=args.layer), indent=2))

"""Locate full-history divergence after corrected layer-three QSA."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups


def verify_moe_readback(run, rank, geometry, *, dense=False, layer=3, selected_site=None):
    prefix = f"layer{layer}-moe-projection"
    plan = json.loads((run / "observations" / f"{prefix}-plan-rank-{rank}.json").read_text())
    sites = {"router", "shared-down_proj"}
    if not dense:
        sites.add("shared-gate")
    if (plan["rank"] != rank or len(plan["sites"]) != len(sites)
            or {site["site"] for site in plan["sites"]} != sites
            or (selected_site is not None and selected_site not in sites)):
        raise ValueError(f"unexpected layer-{layer} MoE plan scope")
    expected = []
    for rows in geometry:
        if rows == 2168:
            continue
        for site in plan["sites"]:
            if selected_site is not None and site["site"] != selected_site:
                continue
            arm, = [arm for arm in site["full_intervention_plan"] if arm["rows"] == rows]
            expected.append(dict(rank=rank, rows=rows, start=arm["start"], stage=site["site"],
                                 updated_words=len(arm["updates"]), weight_sha256=site["weight_sha256"],
                                 stock_output_sha256=arm["gate_sha256"],
                                 canonical_output_sha256=arm["expected_gate_sha256"]))
    actual = read_lines(run, f"{prefix}-intervention-rank-{rank}.jsonl")
    if selected_site is None:
        matches = sorted(json.dumps(row, sort_keys=True) for row in actual) == sorted(
            json.dumps(row, sort_keys=True) for row in expected)
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"layer-{layer} MoE readback differs from its sealed plan")
    return actual


def assess(run, frozen, *, mlp_intervention=False, moe_intervention=False, dense=False):
    if dense:
        leaves = ([Path("grouped/0.json")] if mlp_intervention or moe_intervention else
                  [Path(lane) / f"{wave}.json" for lane in ("solo", "grouped") for wave in range(3)])
        for leaf in leaves:
            if (run / leaf).read_bytes() != (frozen / leaf).read_bytes():
                raise ValueError(f"Dense handoff observer changed the frozen wire at {leaf}")
    result = []
    for rank in (0, 1):
        filename = f"mixed-boundary-rank-{rank}.jsonl"
        decoder = groups(read_lines(run, filename), 280)
        control = groups(read_lines(frozen, filename), 280)
        reference = {block[0]["rows"]: block for block in control}
        if dense:
            for wave, (live, archived) in enumerate(zip(decoder, control, strict=True)):
                for current, prior in zip(live, archived, strict=True):
                    comparable = dict(current)
                    if "history" not in prior:
                        comparable.pop("history", None)
                    affected = current["layer"] > 3 or (
                        current["layer"] == 3 and current["stage"] in ("mlp-input", "mlp-output", "exit"))
                    if moe_intervention:
                        affected = current["layer"] > 3 or (current["layer"] == 3
                                                            and current["stage"] in ("mlp-output", "exit"))
                    if comparable != prior and not ((mlp_intervention or moe_intervention) and wave != 3 and affected):
                        raise ValueError(f"Dense handoff observer changed frozen decoder rank {rank}")
        if len(decoder) != 6 or [block[0]["rows"] for block in decoder[:3]] != [2164] * 3:
            raise ValueError("invalid decoder cohort")
        families = {}
        names = ("mlp-family-layer3", "attention-family-layer4")
        if not dense or mlp_intervention or moe_intervention:
            names += ("layer3-moe",)
        for name in names:
            records = read_lines(run, f"{name}-rank-{rank}.jsonl")
            width = len(records) // len(decoder)
            panels = groups(records, width)
            if len(panels) != len(decoder):
                raise ValueError(f"incomplete panel for {name}")
            for block, panel in zip(decoder, panels, strict=True):
                if any(row["rows"] != block[0]["rows"] or row["rank"] != rank for row in panel):
                    raise ValueError(f"unmatched panel geometry for {name}")
            families[name] = panels

        receipts = []
        if mlp_intervention:
            prefix = "hc-up-layer3-mlp"
            plan = json.loads((run / "observations" / f"{prefix}-plan-rank-{rank}.json").read_text())
            arms = {arm["rows"]: arm for arm in plan["full_intervention_plan"]}
            receipts = read_lines(run, f"{prefix}-intervention-rank-{rank}.jsonl")
            geometry = [block[0]["rows"] for block in decoder]
            expected = []
            for rows in geometry:
                if rows == 2168:
                    continue
                arm = arms[rows]
                expected.append(dict(rank=rank, rows=rows, start=arm["start"],
                                     updated_words=len(arm["updates"]), stock_gate_sha256=arm["gate_sha256"],
                                     canonical_gate_sha256=arm["expected_gate_sha256"]))
            if plan["rank"] != rank or receipts != expected:
                raise ValueError("layer-three MLP readback differs from its sealed plan")
        moe_receipts = verify_moe_readback(
            run, rank, [block[0]["rows"] for block in decoder], dense=dense) if moe_intervention else []
        if dense and moe_intervention:
            rows = read_lines(frozen, f"layer3-moe-rank-{rank}.jsonl")
            stages = {"router", "shared-down_proj", "shared-gate"}
            previous = [row for row in rows if row["stage"] in stages]
            current = [row for cohort in families["layer3-moe"]
                       for row in cohort if row["stage"] in stages]
            if len(previous) != 18 or current != previous:
                raise ValueError("Layer-three stock projection or scalar control changed before substitution")
        witnesses = []
        for sample, block in enumerate(decoder):
            rows = block[0]["rows"]
            if rows != 2292:
                continue
            delta = {}
            prior_block = control[sample] if dense else reference[rows]
            for base, current, prior in zip(decoder[0], block, prior_block, strict=True):
                live = dict(current)
                if "history" not in prior:
                    live.pop("history", None)
                affected_mlp = ("mlp-input", "mlp-output", "exit") if dense else ("mlp-input", "mlp-output")
                check_fidelity = not mlp_intervention or current["layer"] < 3 or (
                    current["layer"] == 3 and current["stage"] not in affected_mlp)
                if moe_intervention:
                    affected_moe = ("mlp-output", "exit") if dense else ("mlp-output",)
                    check_fidelity = current["layer"] < 3 or (
                        current["layer"] == 3 and current["stage"] not in affected_moe)
                if check_fidelity and live != prior:
                    raise ValueError("handoff probe changed the frozen decoder trace")
                if current["layer"] in (3, 4):
                    name = f'{current["layer"]}:{current["stage"]}'
                    delta[name] = len(compare_history(base, current, span=2164))
            if delta["3:attention-output"]:
                raise ValueError("corrected QSA output no longer agrees")
            detail = {}
            for name, panels in families.items():
                detail[name] = {a["stage"]: len(compare_history(a, b, span=2164))
                                for a, b in zip(panels[0], panels[sample], strict=True)}
                if len(detail[name]) != len(panels[0]):
                    raise ValueError(f"duplicate observed stages for {name}")
            first = next((name for name, count in delta.items() if count), None)
            witnesses.append(dict(sample=sample, rows=rows, first_decoder_difference=first,
                                  decoder_changed_blocks=delta, stage_changed_blocks=detail))
        if len(witnesses) < 2:
            raise ValueError("missing repeated matched handoff witness")
        result.append(dict(rank=rank, witnesses=witnesses, mlp_readback=receipts,
                           moe_readback=moe_receipts))
    if not (mlp_intervention or moe_intervention):
        return result
    from assess_grouped_wire import comparisons

    samples = [witness["sample"] for witness in result[0]["witnesses"]]
    if samples != [witness["sample"] for witness in result[1]["witnesses"]]:
        raise ValueError("matched sample geometry differs across ranks")
    solo = json.loads((run / "solo/0.json").read_text())["focal"]
    wire = []
    for sample in samples:
        relative = Path("grouped") / f"{sample - 3}.json"
        actual = json.loads((run / relative).read_text())
        prior = json.loads((frozen / relative).read_text())
        wire.append(dict(sample=sample, focal=comparisons([(solo, actual["focal"])])[0],
                         peer=comparisons([(prior["peer"], actual["peer"])])[0]))
    return {"ranks": result, "wire": wire}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    gates = parser.add_mutually_exclusive_group()
    gates.add_argument("--mlp-intervention", action="store_true")
    gates.add_argument("--moe-intervention", action="store_true")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, mlp_intervention=args.mlp_intervention,
                            moe_intervention=args.moe_intervention, dense=args.dense), indent=2))

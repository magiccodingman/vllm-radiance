"""Classify the bounded Block 9–12 capture against the frozen Block 8 application."""

import argparse
import json
from pathlib import Path

from assess_heldout_block8_frontier import assess as assess_frozen
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read


LAYERS = (9, 10, 11, 12)
GDN_LAYERS = (9, 10, 12)
GDN_STAGES = ("qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced")
STATE_FIELDS = ("accepted", "history_sha256", "recurrent_sha256")


def state_inputs(observer, rank, step, slot, layer):
    receipt = read(observer / f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json")
    if (receipt["rank"], receipt["step"], receipt["slot"]) != (rank, step, slot):
        raise ValueError("native read receipt does not match the sealed packet")
    return {field: receipt[field] for field in STATE_FIELDS}


def assess(root, control, *, state_shadow=False):
    frozen = assess_frozen(root, control)
    observer = root / "panel-1/observer"
    prior = control / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    prior_placements, _ = assessed_placements(prior)
    solo_step, solo_slot, _ = placements[0]
    results = {}
    for rank in (0, 1):
        cases = []
        for (step, slot, rows), (prior_step, prior_slot, _) in zip(placements, prior_placements, strict=True):
            exits = tuple(f"exit.{layer:02d}.block" for layer in LAYERS)
            if any(fingerprint(observer, rank, step, slot, site) !=
                   fingerprint(prior, rank, prior_step, prior_slot, site) for site in exits):
                raise ValueError("passive family trace changed a frozen block exit")
            layers = {}
            for layer, exit_site in zip(LAYERS, exits, strict=True):
                gdn = layer in GDN_LAYERS
                sites = [f"layer{layer}.{kind}" for kind in (
                    "input", "attention_input", "attention_result", "mlp_input", "mlp_result")]
                if gdn:
                    sites[2:2] = [f"gdn{layer}.{stage}" for stage in GDN_STAGES]
                sites.append(exit_site)
                optional = {f"gdn{layer}.out_local", f"gdn{layer}.out_reduced"}
                changes, absent = {}, []
                for site in sites:
                    source = observer / f"heldout-{site}-rank-{rank}-step-{solo_step:03}.json"
                    if site in optional and not source.exists():
                        absent.append(site)
                        continue
                    solo = fingerprint(observer, rank, solo_step, solo_slot, site)
                    current = fingerprint(observer, rank, step, slot, site)
                    changes[site] = [46 + i for i, (a, b) in enumerate(zip(solo, current, strict=True)) if a != b]
                report = dict(changed_positions=changes, unobserved=absent,
                              first_observed_difference=next((site for site, diff in changes.items() if diff), None))
                if gdn:
                    solo = state_inputs(observer, rank, solo_step, solo_slot, layer)
                    current = state_inputs(observer, rank, step, slot, layer)
                    report["state_equal_to_solo"] = {key: current[key] == solo[key] for key in STATE_FIELDS}
                if rows == 4 and (any(changes.values()) or not all(report.get("state_equal_to_solo", {}).values())):
                    raise ValueError("repeat solo changed a measured boundary or native state input")
                layers[layer] = report
            if state_shadow:
                shadow = observer / f"dictionary-gdn9-factorial-rank-{rank}-step-{step:03}.json"
                current = state_inputs(observer, rank, step, slot, 9)
                if current != state_inputs(prior, rank, prior_step, prior_slot, 9):
                    raise ValueError("Block 9 replay changed frozen native state")
                if rows == 4:
                    if shadow.exists():
                        raise ValueError("Block 9 state substitutions reached solo")
                else:
                    report = read(shadow)
                    stock = fingerprint(observer, rank, step, slot, "gdn9.recurrent")
                    solo = fingerprint(observer, rank, solo_step, solo_slot, "gdn9.recurrent")
                    if ((report["rank"], report["step"], report["slot"]) != (rank, step, slot)
                            or not report["stock_exact"] or not report["peers_exact"]
                            or report["variants"]["stock"]["output"] != stock or report["solo"]["output"] != solo
                            or set(report["variants"]) != {"stock", "history", "recurrent", "both"}):
                        raise ValueError("Block 9 state shadow failed stock or peer controls")
                    layers[9]["shadow_from_solo"] = {
                        name: {
                            key: [46 + i for i, (a, b) in enumerate(zip(
                                report["solo"][key], variant[key], strict=True)) if a != b]
                            for key in ("output", "written")
                        }
                        for name, variant in report["variants"].items()
                    }
            if state_shadow:
                shadow = observer / f"dictionary-gdn9-factorial-rank-{rank}-step-{step:03}.json"
                if state_inputs(observer, rank, step, slot, 9) != state_inputs(prior, rank, prior_step, prior_slot, 9):
                    raise ValueError("Block 9 replay changed frozen native state")
                if rows == 4:
                    if shadow.exists():
                        raise ValueError("Block 9 state substitutions reached solo")
                else:
                    report = read(shadow)
                    stock = fingerprint(observer, rank, step, slot, "gdn9.recurrent")
                    solo = fingerprint(observer, rank, solo_step, solo_slot, "gdn9.recurrent")
                    if ((report["rank"], report["step"], report["slot"]) != (rank, step, slot)
                            or not report["stock_exact"] or not report["peers_exact"]
                            or report["variants"]["stock"]["output"] != stock or report["solo"]["output"] != solo
                            or set(report["variants"]) != {"stock", "history", "recurrent", "both"}):
                        raise ValueError("Block 9 state shadow failed stock or peer controls")
                    layers[9]["shadow_from_solo"] = {
                        name: {
                            key: [46 + i for i, (a, b) in enumerate(zip(
                                report["solo"][key], variant[key], strict=True)) if a != b]
                            for key in ("output", "written")
                        }
                        for name, variant in report["variants"].items()
                    }
            cases.append(dict(step=step, slot=slot, rows=rows, layers=layers))
        results[rank] = cases
    return dict(ranks=results, frozen_raw_logits_exact=frozen["frozen_raw_logits_exact"],
                observer_off_exact=frozen["observer_off_exact"], restored_stream=frozen["restored_stream"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("control", type=Path)
    cli.add_argument("--state-shadow", action="store_true")
    cli.add_argument("--state-shadow", action="store_true")
    args = cli.parse_args()
    print(json.dumps(assess(args.root, args.control, state_shadow=args.state_shadow), indent=2))

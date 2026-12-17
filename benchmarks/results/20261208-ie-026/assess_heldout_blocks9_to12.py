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


def assess(root, control, *, state_shadow=False, lineage=False, producer=False, writer_frontier=False):
    frozen = assess_frozen(root, control)
    observer = root / "panel-1/observer"
    prior = control / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    prior_placements, _ = assessed_placements(prior)
    solo_step, solo_slot, _ = placements[0]
    results = {}
    for rank in (0, 1):
        cases = []
        writer_baselines = {}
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
                    if lineage:
                        report["lineage"] = grade_lineage(
                            observer, rank, step, slot, layer, writer_baselines, producer=producer)
                if rows == 4 and (any(changes.values()) or not all(report.get("state_equal_to_solo", {}).values())):
                    raise ValueError("repeat solo changed a measured boundary or native state input")
                layers[layer] = report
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
        if writer_frontier:
            compare_writer_frontier(observer, prior, rank, placements, prior_placements, cases)
        results[rank] = cases
    return dict(ranks=results, frozen_raw_logits_exact=frozen["frozen_raw_logits_exact"],
                observer_off_exact=frozen["observer_off_exact"], restored_stream=frozen["restored_stream"])


def compare_writer_frontier(observer, prior, rank, placements, prior_placements, cases, *, last_layer=8):
    references = {}
    for (step, slot, rows), (prior_step, _, _), case in zip(placements, prior_placements, cases, strict=True):
        writer_step = step - 1
        writer = read(observer / f"packet-rank-{rank}-step-{writer_step:03}.json")
        reader = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
        owner_slot = writer["owners"].index(reader["owners"][slot])
        start = writer["query_starts"][owner_slot]
        if writer["positions"][start:start + 4] != [44, 45, 46, 47]:
            raise ValueError("writer frontier lost authenticated token positions")
        prefix = "writer-frontier-"
        suffix = f"-rank-{rank}-step-{writer_step:03}.json"
        receipts = {}
        for path in sorted(observer.glob(f"{prefix}*{suffix}")):
            site = path.name[len(prefix):-len(suffix)]
            receipt = read(path)
            if ((receipt["rank"], receipt["step"], receipt["slot"], receipt["site"]) !=
                    (rank, writer_step, owner_slot, site)
                    or receipt["positions"] != [44, 45] or len(receipt["sha256"]) != 2):
                raise ValueError(f"invalid writer boundary receipt {site}")
            receipts[site] = receipt["sha256"]
        prior_suffix = f"-rank-{rank}-step-{prior_step - 1:03}.json"
        for path in prior.glob(f"{prefix}*{prior_suffix}"):
            site = path.name[len(prefix):-len(prior_suffix)]
            previous = read(path)
            if receipts.get(site) != previous["sha256"] or previous["positions"] != [44, 45]:
                raise ValueError(f"additional instrumentation changed frozen writer boundary {site}")
        if not {f"writer.exit.{layer:02d}.block" for layer in range(2, last_layer + 1)} <= receipts.keys():
            raise ValueError("writer frontier missed a decoder exit")
        if not references:
            references = receipts
        if receipts.keys() != references.keys():
            raise ValueError("writer frontier sites changed across placements")
        changed = {site: [44 + i for i, (a, b) in enumerate(zip(expected, receipts[site], strict=True)) if a != b]
                   for site, expected in references.items()}
        if rows == 4 and any(changed.values()):
            raise ValueError("writer frontier repeat solo changed")
        case["writer_frontier"] = dict(
            changed_positions=changed,
            unobserved_block_exits=[layer for layer in range(last_layer + 1) if f"writer.exit.{layer:02d}.block" not in changed],
            first_different_writer_exit={
                position: next((layer for layer in range(last_layer + 1)
                                if position in changed.get(f"writer.exit.{layer:02d}.block", ())), None)
                for position in (44, 45)
            },
        )


def assess_block10_writer_frontier(root, control, predecessor):
    """Grade added writer fingerprints against the prior causal run."""
    from assess_heldout_hc8 import grade_corrected_dictionary_down

    report = grade_corrected_dictionary_down(root, control)
    observer, prior = (run / "panel-1/observer" for run in (root, predecessor))
    placements, _ = assessed_placements(observer)
    previous, _ = assessed_placements(prior)
    before = read(predecessor / "grade/gdn9-qkvz-causal.json")
    for rank, cases in report["ranks"].items():
        compare_writer_frontier(observer, prior, rank, placements, previous, cases, last_layer=12)
        baselines = {}
        for (step, slot, rows), (old_step, old_slot, old_rows), case, old_case in zip(
                placements, previous, cases, before["ranks"][str(rank)], strict=True):
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("passive writer trace changed the admitted placement")
            for key in ("native_consumer_states", "block8_canonical_frontier", "first_different_consumer_exit",
                        "raw_logits_exact_to_solo"):
                if json.loads(json.dumps(case[key])) != old_case[key]:
                    raise ValueError(f"passive writer trace changed the frozen {key}")
            live, old = (read(directory / f"target-verifier-rank-{rank}-step-{index:03}.json")
                         for directory, index in ((observer, step), (prior, old_step)))
            if live["hashes"] != old["hashes"] or live["accepted_wire_hmac"] != old["accepted_wire_hmac"]:
                raise ValueError("passive writer trace changed the raw-logit or accepted-wire evidence")
            case["writer_lineage"] = {layer: grade_lineage(
                observer, rank, step, slot, layer, baselines, producer=layer != 9,
            ) for layer in (9, 10, 12)}
    return report


def assess_block9_writer_output_application(root, control, predecessor):
    """Bind the accepted writer substitution and follow its native state consumers."""
    from hashlib import sha256

    from assess_heldout_hc8 import grade_corrected_dictionary_down
    from assess_writer_projection_pair import boundary

    report = grade_corrected_dictionary_down(root, control)
    observer, frozen = (run / "panel-1/observer" for run in (root, predecessor))
    placements, _ = assessed_placements(observer)
    prior, _ = assessed_placements(frozen)
    prefix = observer / "writer-gdn9-out-rank0"
    manifest = prefix.with_suffix(".manifest").read_bytes()
    plan = read(prefix.with_suffix(".manifest"))
    if (sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text()
            or sha256(prefix.with_suffix(".raw").read_bytes()).hexdigest() != plan["canonical_sha256"]
            or plan["positions"] != [45] or plan["rank"] != 0):
        raise ValueError("Block 9 writer output plan failed authentication")
    sites = (
        "gdn9.projection_input", "gdn9.out_local", "gdn9.writer_out_effective", "gdn9.out_reduced",
        "writer.exit.09.block", "layer10.attention_input", "gdn10.qkv", "writer.exit.10.block",
        "layer12.attention_input", "gdn12.qkv", "writer.exit.12.block",
    )
    for rank, cases in report["ranks"].items():
        base = {}
        solo_step, solo_slot, _ = placements[0]
        solo = {site: boundary(observer, rank, solo_step - 1, solo_slot, site) for site in sites}
        for (step, slot, rows), (old_step, old_slot, old_rows), case, arm in zip(
                placements, prior, cases, plan["arms"], strict=True):
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("Block 9 writer correction changed placement")
            current = {site: boundary(observer, rank, step - 1, slot, site) for site in sites}
            for site in ("gdn9.projection_input", "gdn9.out_local"):
                if current[site] != boundary(frozen, rank, old_step - 1, old_slot, site):
                    raise ValueError("Block 9 writer correction changed a frozen stock operand")
            receipt = observer / f"writer-gdn9-out-apply-rank-{rank}-step-{step-1:03}.json"
            effective = current["gdn9.writer_out_effective"]
            stock = current["gdn9.out_local"]
            if rank == 0:
                if (read(receipt) != dict(rank=0, step=step - 1, reference_step=arm["step"], slot=slot,
                                          positions=[45], peers_exact=True,
                                          canonical_sha256=plan["canonical_sha256"])
                        or effective != [stock[0], plan["canonical_sha256"]]):
                    raise ValueError("Block 9 writer correction differs from the sealed position and payload")
            elif receipt.exists() or effective != stock:
                raise ValueError("Block 9 writer correction reached the protected rank")
            case["writer_output_frontier"] = {
                site: [44 + i for i, (a, b) in enumerate(zip(solo[site], hashes, strict=True)) if a != b]
                for site, hashes in current.items()
            }
            case["writer_lineage"] = {layer: grade_lineage(
                observer, rank, step, slot, layer, base,
                producer=layer != 9 and not (layer == 10 and (observer / "writer-gdn10-rank0.manifest").is_file()),
            ) for layer in (9, 10, 12)}
    return report


def assess_block9_writer_mlp_frontier(root, control, predecessor):
    report = assess_block9_writer_output_application(root, control, predecessor)
    observer, frozen = (run / "panel-1/observer" for run in (root, predecessor))
    placements, _ = assessed_placements(observer)
    previous, _ = assessed_placements(frozen)
    for rank, cases in report["ranks"].items():
        compare_writer_frontier(observer, frozen, rank, placements, previous, cases, last_layer=12)
        for (step, _, _), (old_step, _, _), case in zip(placements, previous, cases, strict=True):
            live, old = (read(directory / f"target-verifier-rank-{rank}-step-{index:03}.json")
                         for directory, index in ((observer, step), (frozen, old_step)))
            if live["hashes"] != old["hashes"] or live["accepted_wire_hmac"] != old["accepted_wire_hmac"]:
                raise ValueError("Block 9 MLP tracing changed the output evidence")
            sites = case["writer_frontier"]["changed_positions"]
            if not {"mlp_hc9.norm", "mlp_hc9.down_packed", "mlp_hc9.up", "layer9.mlp_input",
                    "layer9.mlp_result", "writer.exit.09.block", "mlp9.router", "mlp9.experts"} <= sites.keys():
                raise ValueError("Block 9 MLP trace missed a required boundary")
    return report


def assess_block9_writer_shared_application(root, control, predecessor):
    """Authenticate the shared gate/up replay and follow the native Block 10 read."""
    from hashlib import sha256

    from assess_writer_projection_pair import boundary

    report = assess_block9_writer_output_application(root, control, predecessor)
    observer, frozen = (run / "panel-1/observer" for run in (root, predecessor))
    layouts, _ = assessed_placements(observer)
    prior, _ = assessed_placements(frozen)
    prefix = observer / "writer-mlp9-rank0"
    manifest = prefix.with_suffix(".manifest").read_bytes()
    plan = json.loads(manifest)
    raw = prefix.with_suffix(".raw").read_bytes()
    if (sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text()
            or len(raw) != 1024 or sha256(raw).hexdigest() != plan["canonical_sha256"]
            or (plan["rank"], plan["positions"], plan["family"], plan["width"]) != (0, [45], "writer-mlp9", 512)):
        raise ValueError("Block 9 writer shared reference failed authentication")
    writer_sites = ("mlp9.gate-up.effective", "mlp9.down.input", "mlp9.down.output", "mlp9.shared",
                    "mlp9.experts", "layer9.mlp_result", "writer.exit.09.block", "layer10.attention_input")
    reader_sites = ("layer10.input", "layer10.attention_input", "gdn10.qkv", "gdn10.conv",
                    "gdn10.recurrent", "gdn10.normalized", "gdn10.out_local", "gdn10.out_reduced",
                    "layer10.mlp_input", "layer10.mlp_result", "exit.10.block")
    solo_step, solo_slot, _ = layouts[0]
    for rank, cases in report["ranks"].items():
        solo_writer = {site: boundary(observer, rank, solo_step - 1, solo_slot, site) for site in writer_sites}
        solo_reader = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in reader_sites}
        for (step, slot, rows), (old_step, old_slot, old_rows), arm, case in zip(
                layouts, prior, plan["arms"], cases, strict=True):
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("writer shared correction changed placement")
            for site in ("gdn9.out_reduced", "layer9.mlp_input", "mlp9.router",
                         "mlp9.gate-up.input", "mlp9.gate-up.output"):
                if boundary(observer, rank, step - 1, slot, site) != boundary(frozen, rank, old_step - 1, old_slot, site):
                    raise ValueError(f"writer shared correction changed frozen {site}")
            receipt = observer / f"writer-mlp9-apply-rank-{rank}-step-{step-1:03}.json"
            effective = boundary(observer, rank, step - 1, slot, "mlp9.gate-up.effective")
            stock = boundary(observer, rank, step - 1, slot, "mlp9.gate-up.output")
            if rank == 0:
                if (read(receipt) != dict(rank=0, step=step - 1, reference_step=arm["step"], slot=slot,
                                          positions=[45], peers_exact=True,
                                          canonical_sha256=plan["canonical_sha256"])
                        or effective != [stock[0], plan["canonical_sha256"]]):
                    raise ValueError("writer shared correction differs from its certified payload")
            elif receipt.exists() or effective != stock:
                raise ValueError("writer shared correction reached the protected rank")
            case["writer_shared_frontier"] = {
                site: [44 + i for i, (a, b) in enumerate(zip(
                    hashes, boundary(observer, rank, step - 1, slot, site), strict=True)) if a != b]
                for site, hashes in solo_writer.items()
            }
            case["block10_reader_frontier"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(
                    hashes, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site, hashes in solo_reader.items()
            }
    return report


def grade_lineage(observer, rank, step, slot, layer, baselines, *, producer=False):
    writer_step = step - 1
    writer, reader = [
        read(observer / f"packet-rank-{rank}-step-{number:03}.json") for number in (writer_step, step)
    ]
    owner_slot = writer["owners"].index(reader["owners"][slot])
    position = writer["query_starts"][owner_slot]
    target = reader["query_starts"][slot]
    conv = read(observer / f"dictionary-gdn{layer}-conv-writer-rank-{rank}-step-{writer_step:03}.json")
    recurrent = read(observer / f"dictionary-gdn{layer}-writer-rank-{rank}-step-{writer_step:03}.json")
    state = read(observer / f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json")
    offset = state["accepted"] - 1
    if (writer["positions"][position:position + 4] != [44, 45, 46, 47]
            or reader["positions"][target] != 46 or offset != 1
            or any((item["rank"], item["step"], item["slot"]) != (rank, writer_step, owner_slot)
                   for item in (conv, recurrent))
            or state["conv_index"] != conv["cache_index"]
            or state["recurrent_index"] != recurrent["indices"][offset]
            or state["history_sha256"] != conv["windows"][offset]
            or state["recurrent_sha256"] != recurrent["written"][offset]["full"]):
        raise ValueError(f"Block {layer} failed native writer/reader lineage")
    baseline_conv, baseline_recurrent = baselines.setdefault(layer, (conv, recurrent))
    result = dict(
        writer_step=writer_step, owner_slot=owner_slot, accepted_position=45,
        read_matches_native_writer=True,
        incoming_history_exact=conv["consumed_history_sha256"] == baseline_conv["consumed_history_sha256"],
        incoming_recurrent_exact=recurrent["incoming"]["full"] == baseline_recurrent["incoming"]["full"],
        projection_changed_positions=[44 + i for i, (a, b) in enumerate(zip(
            conv["packed"], baseline_conv["packed"], strict=True)) if a != b],
        recurrent_operands_changed_positions={
            key: [44 + i for i, (a, b) in enumerate(zip(
                values, baseline_recurrent["operands"][key], strict=True)) if a != b]
            for key, values in recurrent["operands"].items()
        },
    )


    if producer:
        frame = read(observer / f"dictionary-gdn{layer}-producer-qkvz-rank-{rank}-step-{writer_step:03}.json")
        if ((frame["rank"], frame["step"], frame["slot"]) != (rank, writer_step, owner_slot)
                or frame["qkv"] != conv["packed"]):
            raise ValueError(f"Block {layer} projection capture did not feed the native writer")
        first = baselines.setdefault((layer, "producer"), frame)
        if any(frame[key] != first[key] for key in ("storage", "stride")):
            raise ValueError(f"Block {layer} writer projection changed weight storage")
        result["producer_input_changed_positions"] = [
            44 + i for i, (a, b) in enumerate(zip(first["inputs"], frame["inputs"], strict=True)) if a != b
        ]
        result["producer_z_changed_positions"] = [
            44 + i for i, (a, b) in enumerate(zip(first["z"], frame["z"], strict=True)) if a != b
        ]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("control", type=Path)
    cli.add_argument("--state-shadow", action="store_true")
    cli.add_argument("--lineage", action="store_true")
    cli.add_argument("--producer", action="store_true")
    cli.add_argument("--writer-frontier", action="store_true")
    args = cli.parse_args()
    print(json.dumps(assess(args.root, args.control, state_shadow=args.state_shadow, lineage=args.lineage or args.producer or args.writer_frontier,
                            producer=args.producer or args.writer_frontier, writer_frontier=args.writer_frontier), indent=2))

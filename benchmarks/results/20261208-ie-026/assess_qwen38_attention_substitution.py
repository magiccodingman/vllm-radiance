"""Assess the protected one-row attention intervention against both frozen arms."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from assess_qwen38_attention_trace import FOCAL, STAGES, compare, focal_record, focal_value


def load(path):
    return json.loads(path.read_text())


def logits_row(path, step):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    row, = [row for record in records if record["step"] == step
            for row in record["rows"] if row["position"] == FOCAL]
    return row


def assess(root, shadow, frozen):
    baseline = compare(shadow, frozen, require_prefix_replay=True)
    if not all(row["prefix_replay"]["paged_matches_target_only"] for row in baseline["results"]):
        raise ValueError("The frozen paged replay must match target-only")
    image = (root / "target/image-id.txt").read_text().strip()
    wire = load(root / "mtp.json")
    if (image != baseline["image"] or wire["fixture_digest"] != baseline["fixture_digest"]
            or wire["unmarked_stock_exact"] is not True):
        raise ValueError("The intervention changed its image, fixture or unmarked MTP wire")
    results = []
    for rank in (0, 1):
        target_root = root / "capture/control"
        shadow_root = shadow / "capture/mtp"
        treated_root = root / "capture/mtp"
        trace_name = f"gdn0-rank{rank}.jsonl"
        layers_name = f"layers-rank{rank}.jsonl"
        logits_name = f"rank{rank}.jsonl"
        treated_trace = focal_record(treated_root / trace_name, state="layer3_paged_substitution")
        shadow_trace = focal_record(shadow_root / trace_name, state="layer3_prefix_replay")
        target_trace = focal_record(target_root / trace_name, state="layer3_attention")
        a, b, c = (row["states"] for row in (treated_trace, shadow_trace, target_trace))
        if (a["layer3_paged_substitution"] is not True
                or a["layer3_prefix_replay"] != b["layer3_prefix_replay"]
                or a["layer3_logical_kv"] != b["layer3_logical_kv"]
                or a["layer3_attention"]["core"]["inputs"] != b["layer3_attention"]["core"]["inputs"]
                or a["layer3_attention"]["core"]["output"] != c["layer3_attention"]["core"]["output"]):
            raise ValueError("Failed to bind substituted attention to the two frozen arms")
        records = [focal_record(folder / layers_name) for folder in (target_root, shadow_root, treated_root)]
        if (any(row["rank"] != rank for row in records)
                or records[-1]["step"] != treated_trace["step"]
                or records[-1]["positions"] != treated_trace["positions"]
                or not records[0]["layers"].keys() == records[1]["layers"].keys() == records[2]["layers"].keys()):
            raise ValueError("The decoder capture changed rank, position or layer inventory")
        target, stock, treated = [
            {int(key): focal_value(value, row["positions"].index(FOCAL)) for key, value in row["layers"].items()}
            for row in records
        ]
        if any(target[i] != treated[i] or stock[i] != treated[i] for i in range(3)):
            raise ValueError("The substitution changed a preceding decoder layer")
        logits = [logits_row(folder / logits_name, row["step"])
                  for folder, row in zip((target_root, shadow_root, treated_root), records, strict=True)]
        matches = {arm: {field: logits[i][field] == logits[-1][field]
                         for field in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")}
                   for i, arm in enumerate(("target_only", "stock_mtp"))}
        results.append(dict(rank=rank,
                            first_target_unequal_layer=next((i for i in sorted(treated) if treated[i] != target[i]), None),
                            changed_layers_vs_mtp=[i for i in sorted(treated) if treated[i] != stock[i]],
                            downstream_matches=matches,
                            capture_sha256={name: sha256((treated_root / name).read_bytes()).hexdigest()
                                            for name in (trace_name, layers_name, logits_name)}))
    return dict(run=root.name, shadow=shadow.name, image=image, wire=wire, results=results)


def compare_family(root, reference, *, target_toggle=None):
    """Require exact frozen wires and passive observer fidelity before comparing layers."""
    if (root / "target/image-id.txt").read_text() != (reference / "target/image-id.txt").read_text():
        raise ValueError("Attention family observer changed the installed image")
    arms = ("control", "mtp")
    for arm in arms:
        wire = load(root / f"{arm}.json")
        if wire != load(reference / f"{arm}.json") or wire["unmarked_stock_exact"] is not True:
            raise ValueError(f"Attention family observer changed the frozen {arm} wire")
    if target_toggle is not None:
        from check_qwen38_control_fidelity import assess_toggle

        audit = assess_toggle(target_toggle)
        if (audit["image"] != (root / "target/image-id.txt").read_text().strip()
                or not all(audit[key] for key in (
                    "stock_exact", "off_frozen_exact", "on_frozen_exact",
                    "off_repeat_exact", "on_repeat_exact"))):
            raise ValueError("Target-only observer toggle did not preserve the frozen controls")
    results = []
    for rank in (0, 1):
        rows = {}
        for arm in arms:
            frozen = reference / "capture" / arm
            name = f"gdn0-rank{rank}.jsonl"
            layers_name = f"layers-rank{rank}.jsonl"
            old = focal_record(frozen / name, state="layer3_attention")
            old_layers = focal_record(frozen / layers_name)
            if arm == "control" and target_toggle is not None:
                capture = target_toggle / "capture/control"
                # The ordered admissions were independently validated above. Select the
                # first enabled request and its own decoder record before binding it.
                def selected(file):
                    return [row for row in map(json.loads, file.read_text().splitlines())
                            if FOCAL in row["positions"]][1]

                focal, layers = selected(capture / name), selected(capture / layers_name)
            else:
                capture = root / "capture" / arm
                focal = focal_record(capture / name, state="attention_family")
                layers = focal_record(capture / layers_name)
            sites = focal["states"].pop("attention_family")
            if (focal["rank"] != rank or layers["rank"] != rank
                    or layers["step"] != focal["step"] or layers["positions"] != focal["positions"]):
                raise ValueError("Attention family records disagree on the focal execution")
            for actual, expected, label in ((focal, old, "focal witness"),
                                             (layers, old_layers, "decoder layer history")):
                if {k: v for k, v in actual.items() if k != "step"} != {
                        k: v for k, v in expected.items() if k != "step"}:
                    raise ValueError(f"Attention family observer changed the {label}")
            if set(sites) != {"7", "11"} or any(
                    set(stages) != set(STAGES)
                    or any(set(boundary) != {"inputs", "output"} for boundary in stages.values())
                    for stages in sites.values()):
                raise ValueError("Incomplete attention family observations")
            rows[arm] = sites
        results.append(dict(rank=rank, layers={
            layer: {site: {field: rows["control"][layer][site][field] == rows["mtp"][layer][site][field]
                           for field in ("inputs", "output")}
                    for site in STAGES}
            for layer in ("7", "11")
        }))
    return results


def audit_state_progression(root, reference):
    """Report consumed and whole-slot evidence without changing the fidelity gate."""
    image = (root / "target/image-id.txt").read_text().strip()
    if (image != (reference / "target/image-id.txt").read_text().strip()
            or load(root / "mtp.json") != load(reference / "mtp.json")):
        raise ValueError("State audit changed the image or frozen MTP response")
    evidence = []
    for rank in (0, 1):
        current, frozen = (folder / "capture/mtp" / f"gdn0-rank{rank}.jsonl"
                           for folder in (root, reference))

        def indexed(path):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            by_position = {tuple(row["positions"]): row for row in rows}
            if len(rows) != len(by_position) or any(row["rank"] != rank for row in rows):
                raise ValueError("Duplicate or misattributed state observation")
            return by_position

        a, b = map(indexed, (current, frozen))
        for position, accepted in ((14, 1), (26, 4)):
            live, old = a[(position,)], b[(position,)]
            if live["step"] != old["step"]:
                raise ValueError("Verifier step changed")
            left, right = (row["states"]["r4d_verifier"] for row in (live, old))
            if any(state["accepted"] != [accepted] or len(state["recurrent_slots"]) != 4
                   or state["conv_columns"] != 6 for state in (left, right)):
                raise ValueError("Verifier state geometry changed")
            rows_exact = [x == y for x, y in zip(left["recurrent_slots"],
                                                 right["recurrent_slots"], strict=True)]
            evidence.append(dict(rank=rank, position=position, step=live["step"],
                                 accepted_tokens=accepted, observed_rows_exact=live["rows"] == old["rows"],
                                 convolution_operands_exact=(live["rows"]["convolution_operands"]
                                                             == old["rows"]["convolution_operands"]),
                                 whole_convolution_slot_exact=left["conv_slot"] == right["conv_slot"],
                                 recurrent_slot_equality=rows_exact,
                                 recurrent_entry_exact=rows_exact[accepted - 1]))
    return dict(run=root.name, reference=reference.name, image=image, observations=evidence)


def audit_verifier_window(root, reference, observations):
    """Bind observed state endpoints to the retained intermediate verifier rows."""
    result = []
    for rank in (0, 1):
        records = []
        for folder in (root, reference):
            path = folder / "capture/mtp" / f"rank{rank}.jsonl"
            trace = [json.loads(line) for line in path.read_text().splitlines()]
            if any(row["rank"] != rank for row in trace) or [
                    row["step"] for row in trace] != list(range(len(trace))):
                raise ValueError("Verifier trace steps are missing, reordered, or misattributed")
            records.append(trace)
        live, frozen = records
        endpoints = [row for row in observations if row["rank"] == rank]
        first, last = (row["step"] for row in endpoints)
        if len(live) != len(frozen) or not 0 <= first < last < len(live):
            raise ValueError("Verifier trace does not span the state observations")
        for row in endpoints:
            if any(row["position"] not in {item["position"] for item in trace[row["step"]]["rows"]}
                   for trace in records):
                raise ValueError("Verifier trace does not bind the observed state position")
        steps = []
        for step in range(first, last + 1):
            a, b = live[step], frozen[step]
            keys = ("position", "token")
            identity = lambda row: tuple(row[key] for key in keys)
            if (a["scheduled"] != b["scheduled"]
                    or [identity(row) for row in a["rows"]] != [identity(row) for row in b["rows"]]):
                raise ValueError("Verifier schedule or token identity changed")
            steps.append(dict(step=step, positions=[row["position"] for row in a["rows"]],
                              hidden_exact=all(x["hidden_sha256"] == y["hidden_sha256"]
                                               for x, y in zip(a["rows"], b["rows"], strict=True)),
                              logits_exact=all(x["logits_sha256"] == y["logits_sha256"]
                                               for x, y in zip(a["rows"], b["rows"], strict=True))))
        result.append(dict(rank=rank, observed_trace_steps=len(live),
                           all_retained_records_exact=live == frozen, state_interval=steps))
    return result


def assess_intermediate_state(root, reference):
    """Admit extra state observations only with exact frozen verifier output."""
    audit = audit_state_progression(root, reference)
    for row in audit["observations"]:
        if (not row["observed_rows_exact"] or not row["whole_convolution_slot_exact"]
                or not all(row["recurrent_slot_equality"])):
            raise ValueError("An original state checkpoint changed during added observation")
    verifier = audit_verifier_window(root, reference, audit["observations"])
    if not all(row["all_retained_records_exact"] for row in verifier):
        raise ValueError("Added state observation changed a frozen verifier record")
    rows = []
    for rank_audit in verifier:
        rank = rank_audit["rank"]
        path = root / "capture/mtp" / f"gdn0-rank{rank}.jsonl"
        states = [json.loads(line) for line in path.read_text().splitlines()]
        interval = rank_audit["state_interval"][1:-1]
        for scheduled in interval:
            step = scheduled["step"]
            match = [row for row in states if row["step"] == step and row["rank"] == rank]
            if len(match) != 1:
                raise ValueError("Missing or duplicated intermediate state observation")
            row = match[0]
            position, = row["positions"]
            state = row["states"]["r4d_verifier"]
            accepted, = state["accepted"]
            if (position not in scheduled["positions"] or type(accepted) is not int
                    or not 1 <= accepted <= 4 or state["conv_columns"] != 6
                    or len(state["recurrent_slots"]) != 4 or not row["rows"]["convolution_operands"]):
                raise ValueError("Intermediate state disagrees with the observed verifier geometry")
            rows.append(dict(rank=rank, step=step, position=position, accepted_tokens=accepted,
                             recurrent_input_slot_offset=accepted - 1,
                             convolution_history_start=accepted - 1))
    return {**audit, "verifier_window": verifier, "intermediate_state": rows}


def compare_intermediate_arms(root, reference, paired_root, paired_reference):
    original = assess_intermediate_state(root, reference)
    paired = assess_intermediate_state(paired_root, paired_reference)
    if (original["image"] != paired["image"]
            or original["intermediate_state"] != paired["intermediate_state"]):
        raise ValueError("Arms disagree on image or intermediate verifier geometry")
    interval = audit_verifier_window(root, paired_root, original["observations"])
    if not all(row["all_retained_records_exact"] for row in interval):
        raise ValueError("Arms do not share the same retained verifier trace")
    comparison = []
    for row in original["intermediate_state"]:
        rank, step = row["rank"], row["step"]
        records = []
        for folder in (root, paired_root):
            path = folder / f"capture/mtp/gdn0-rank{rank}.jsonl"
            record, = [record for record in map(json.loads, path.read_text().splitlines())
                       if record["step"] == step]
            records.append(record)
        left, right = records
        a, b = (record["states"]["r4d_verifier"] for record in records)
        slots_exact = [x == y for x, y in zip(a["recurrent_slots"], b["recurrent_slots"], strict=True)]
        comparison.append({
            **row,
            "consumed_recurrent_exact": slots_exact[row["recurrent_input_slot_offset"]],
            "consumed_convolution_operands_exact":
                left["rows"]["convolution_operands"] == right["rows"]["convolution_operands"],
            "whole_convolution_slot_exact": a["conv_slot"] == b["conv_slot"],
            "recurrent_slots_exact": slots_exact,
        })
    return dict(original=original["run"], paired=paired["run"], image=original["image"],
                verifier_window=interval, comparison=comparison)


def compare_layer7_cache(root, reference, control, frozen_control, *, shadow_reference=None,
                         batch_reference=None):
    """Compare the same layer-seven causal history after observer fidelity checks."""
    from check_qwen38_control_fidelity import qualify_layer7_control

    control_audit = qualify_layer7_control(control, frozen_control)
    audit = audit_state_progression(root, reference)
    if audit["image"] != control_audit["image"] or any(
            not row["observed_rows_exact"] or not row["whole_convolution_slot_exact"]
            or not all(row["recurrent_slot_equality"]) for row in audit["observations"]):
        raise ValueError("Layer-seven probe changed a frozen MTP state or image")
    traces = audit_verifier_window(root, reference, audit["observations"])
    if not all(row["all_retained_records_exact"] for row in traces):
        raise ValueError("Layer-seven probe changed the frozen MTP verifier trace")
    result = []
    for rank in (0, 1):
        name = f"gdn0-rank{rank}.jsonl"
        base = focal_record(reference / "capture/mtp" / name, state="attention_family")
        mtp = focal_record(root / "capture/mtp" / name, state="layer7_logical_kv")
        cache, geometry = (mtp["states"].pop(key) for key in
                           ("layer7_logical_kv", "layer7_cache_geometry"))
        replay = None
        if shadow_reference is not None:
            replay = mtp["states"].pop("layer7_prefix_replay")
        batched = None
        if batch_reference is not None:
            batched = {str(index): mtp["states"].pop(f"layer{index}_batch_paged_shadow")
                       for index in (3, 7)}
            for witness in batched.values():
                if (witness["causal_lengths"] != [15, 16, 17, 18]
                        or len(witness["batch_matches_serial"]) != 4
                        or any(type(value) is not bool for value in witness["batch_matches_serial"])
                        or type(witness["focal_matches_paged"]) is not bool):
                    raise ValueError("Batched paged replay lacks all four verified causal rows")
        if mtp != base:
            raise ValueError("Layer-seven probe perturbed the frozen MTP observer")
        if (geometry["query_rows"] != 4 or not 0 <= geometry["focal_local_row"] < 4
                or geometry["sequence_length"] - (4 - geometry["focal_local_row"]) != FOCAL
                or cache["length"] != FOCAL + 1 or len(cache["scales"]) != 2):
            raise ValueError("Layer-seven MTP cache geometry changed")
        path = control / "capture/control" / name
        enabled = [row["states"] for row in map(json.loads, path.read_text().splitlines())
                   if FOCAL in row["positions"] and "layer7_logical_kv" in row["states"]]
        target, repeat = enabled
        if target["attention_family"]["7"] != repeat["attention_family"]["7"]:
            raise ValueError("Target-only layer-seven boundaries changed between enabled requests")
        expected = target["layer7_logical_kv"]
        boundaries = mtp["states"]["attention_family"]["7"]
        result.append(dict(
            rank=rank,
            target_geometry=target["layer7_cache_geometry"], mtp_geometry=geometry,
            scales_exact=cache["scales"] == expected["scales"],
            block_size=[expected["block_size"], cache["block_size"]],
            unequal_cache_positions={part: [i for i, (a, b) in enumerate(
                zip(expected[part], cache[part], strict=True)) if a != b]
                for part in ("keys", "values")},
            boundaries={site: {key: boundaries[site][key] == target["attention_family"]["7"][site][key]
                               for key in ("inputs", "output")} for site in STAGES},
        ))
        if shadow_reference is not None:
            current = result[-1]
            if current != shadow_reference["results"][rank] or shadow_reference["image"] != audit["image"]:
                raise ValueError("Layer-seven cache or boundary witness changed during shadow replay")
            stock = boundaries["core"]["output"]
            target_output = target["attention_family"]["7"]["core"]["output"]
            errors = replay["fp64_relative_l2"]
            if (replay["explicit_stock_exact"] is not True or [replay["stock"]] != stock
                    or replay["focal_query_row"] != geometry["focal_local_row"]
                    or type(replay["changed_words"]) is not int or replay["changed_words"] < 0
                    or set(errors) != {"stock_mtp", "cache_backed_prefix", "paged"}
                    or any(not math.isfinite(value) or value < 0 for value in errors.values())):
                raise ValueError("Layer-seven shadow replay did not bind the stock attention result")
            current["shadow_replay"] = {
                "changed_words": replay["changed_words"],
                "cache_backed_matches_target_only": [replay["cache_backed"]] == target_output,
                "paged_matches_target_only": [replay["paged"]] == target_output,
                "fp64_relative_l2": errors,
            }
        if batch_reference is not None:
            if result[-1] != batch_reference["results"][rank] or batch_reference["image"] != audit["image"]:
                raise ValueError("Batched paged probe changed its frozen single-row replay")
            result[-1]["batched_paged_shadow"] = batched
    return dict(run=root.name, reference=reference.name, control=control.name,
                image=audit["image"], results=result)


def assess_combined_attention(root, shadow, control, frozen_control, target_reference):
    """Compare the two sealed substitutions to stock and the one-site shadow."""
    from check_qwen38_control_fidelity import qualify_layer7_control
    from qwen38_mtp_wire_capture import digest

    target_audit = qualify_layer7_control(control, frozen_control)
    image = (root / "target/image-id.txt").read_text().strip()
    wire = load(root / "mtp.json")
    reference_wire = load(shadow / "mtp.json")
    archived_target_wire = load(target_reference / "control.json")
    if (image != (target_reference / "target/image-id.txt").read_text().strip()
            or archived_target_wire["unmarked_stock_exact"] is not True
            or archived_target_wire["candidate_sha256"] != frozen_control["responses"][1]["sha256"]
            or archived_target_wire["fixture_digest"] != reference_wire["fixture_digest"]):
        raise ValueError("Target-only scores are not bound to the frozen response")
    if (image != target_audit["image"] or image != (shadow / "target/image-id.txt").read_text().strip()
            or wire["fixture_digest"] != reference_wire["fixture_digest"]
            or wire["unmarked_stock_exact"] is not True):
        raise ValueError("Combined intervention changed image, fixture, or stock wire")
    results = []
    for rank in (0, 1):
        name = f"gdn0-rank{rank}.jsonl"
        layers_name = f"layers-rank{rank}.jsonl"
        target_dir = control / "capture/control"
        current_dir, shadow_dir = (folder / "capture/mtp" for folder in (root, shadow))
        target = [row for row in map(json.loads, (target_dir / name).read_text().splitlines())
                  if "layer7_logical_kv" in row["states"]][0]
        target_rank = target_audit["worker_admission"][rank]
        archived_dir = target_reference / "capture/control"
        target_layers = focal_record(archived_dir / layers_name)
        if (target_layers["rank"] != rank or any(
                arm["decoder_sha256"] != digest(target_layers["layers"])
                or arm["positions"] != target_layers["positions"] for arm in target_rank["arms"])):
            raise ValueError("Archived target-only logits do not bind the verified decoder witness")
        observed, baseline = (focal_record(folder / name, state="layer7_prefix_replay")
                              for folder in (current_dir, shadow_dir))
        a, b, c = (record["states"] for record in (observed, baseline, target))
        if (observed["rank"] != rank or baseline["rank"] != rank
                or a["layer7_paged_substitution"] is not True
                or a["layer3_paged_substitution"] is not True
                or any(a[key] != b[key] for key in (
                    "layer3_prefix_replay", "layer3_logical_kv", "layer3_attention",
                    "layer7_prefix_replay", "layer7_logical_kv", "layer7_cache_geometry"))
                or observed["rows"] != baseline["rows"]):
            raise ValueError("Combined intervention did not preserve its two sealed attention inputs")
        core = a["attention_family"]["7"]["core"]
        if (core["inputs"] != b["attention_family"]["7"]["core"]["inputs"]
                or core["output"] != c["attention_family"]["7"]["core"]["output"]):
            raise ValueError("Layer-seven substitution did not exactly reproduce target-only")
        current, before = (focal_record(folder / layers_name) for folder in (current_dir, shadow_dir))
        if any((row["rank"], row["step"], row["positions"]) !=
               (trace["rank"], trace["step"], trace["positions"])
               for row, trace in ((current, observed), (before, baseline))):
            raise ValueError("Combined intervention decoder observations do not bind the focal step")
        focused = [
            {int(key): focal_value(value, row["positions"].index(FOCAL))
             for key, value in row["layers"].items()}
            for row in (target_layers, before, current)
        ]
        target_outputs, baseline_outputs, outputs = focused
        if not target_outputs.keys() == baseline_outputs.keys() == outputs.keys():
            raise ValueError("Combined intervention changed the observed layer inventory")
        if any(outputs[i] != baseline_outputs[i] or outputs[i] != target_outputs[i] for i in range(7)):
            raise ValueError("Combined intervention changed a layer before the second substitution")
        target_logits, old_logits, live_logits = (
            logits_row(folder / f"rank{rank}.jsonl", row["step"])
            for folder, row in ((archived_dir, target_layers), (shadow_dir, before), (current_dir, current))
        )
        if not target_logits["token"] == old_logits["token"] == live_logits["token"]:
            raise ValueError("Combined intervention changed the focal input token")
        results.append(dict(
            rank=rank, layer7_decoder_exact=outputs[7] == target_outputs[7],
            first_target_unequal_layer=next(
                (i for i in sorted(outputs) if outputs[i] != target_outputs[i]), None),
            downstream_matches={arm: {key: candidate[key] == live_logits[key]
                                       for key in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")}
                                for arm, candidate in (("target_only", target_logits), ("layer3_only", old_logits))},
        ))
    return dict(run=root.name, reference=shadow.name, control=control.name,
                image=image, wire=wire, target_reference=target_reference.name, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("shadow", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--family-reference", type=Path)
    parser.add_argument("--target-toggle", type=Path)
    parser.add_argument("--state-progression-reference", type=Path)
    parser.add_argument("--include-verifier-window", action="store_true")
    parser.add_argument("--require-intermediate-state", action="store_true")
    parser.add_argument("--paired-root", type=Path)
    parser.add_argument("--paired-reference", type=Path)
    parser.add_argument("--layer7-control", type=Path)
    parser.add_argument("--layer7-shadow-reference", type=Path)
    parser.add_argument("--combined-control", type=Path)
    parser.add_argument("--combined-target-reference", type=Path)
    parser.add_argument("--batch-paged-reference", type=Path)
    args = parser.parse_args()
    if args.batch_paged_reference and not args.layer7_shadow_reference:
        parser.error("Batched comparison requires both cache and single-row shadow references")
    if bool(args.combined_control) != bool(args.combined_target_reference):
        parser.error("Combined assessment requires both target-only control roots")
    if args.combined_control:
        result = assess_combined_attention(args.root, args.shadow, args.combined_control,
                                           load(args.frozen), args.combined_target_reference)
        print(json.dumps(result, indent=2))
        raise SystemExit(0)
    if args.layer7_shadow_reference and not args.layer7_control:
        parser.error("Layer-seven shadow comparison requires the matched target-only control")
    if args.layer7_control:
        if not args.state_progression_reference:
            parser.error("Layer-seven comparison requires the frozen MTP reference")
        result = compare_layer7_cache(args.root, args.state_progression_reference,
                                      args.layer7_control, load(args.frozen),
                                      shadow_reference=load(args.layer7_shadow_reference)
                                      if args.layer7_shadow_reference else None,
                                      batch_reference=load(args.batch_paged_reference)
                                      if args.batch_paged_reference else None)
        print(json.dumps(result, indent=2))
        raise SystemExit(0)
    if bool(args.paired_root) != bool(args.paired_reference):
        parser.error("paired comparison requires both roots")
    if args.paired_root and not args.require_intermediate_state:
        parser.error("paired comparison requires intermediate state qualification")
    if args.state_progression_reference is not None:
        reference = args.state_progression_reference
        if args.paired_root:
            result = compare_intermediate_arms(args.root, reference, args.paired_root, args.paired_reference)
        elif args.require_intermediate_state:
            result = assess_intermediate_state(args.root, reference)
        else:
            result = audit_state_progression(args.root, reference)
            if args.include_verifier_window:
                result["verifier_window"] = audit_verifier_window(
                    args.root, reference, result["observations"])
        print(json.dumps(result, indent=2))
        raise SystemExit(0)
    result = assess(args.root, args.shadow, load(args.frozen))
    if args.family_reference is not None:
        result["attention_family"] = compare_family(args.root, args.family_reference,
                                                     target_toggle=args.target_toggle)
    print(json.dumps(result, indent=2))

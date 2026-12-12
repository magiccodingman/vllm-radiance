"""Separate the patched mixed requests from the matched untouched controls."""

import argparse
import json
from pathlib import Path

from assess_layer2_recurrence_state import compare_history


def read_lines(root, name):
    path = root / "observations" / name
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("oversized attention HC intervention receipt")
    return [json.loads(line) for line in path.read_text().splitlines()]


def assess_rank(stock, candidate, rank, *, full=False, span=2049):
    taps = f"attention-mix-rank-{rank}.jsonl"
    left = read_lines(stock, taps)
    right = read_lines(candidate, taps)
    if len(left) != 24 or left != right:
        raise ValueError("pre-intervention HC stage fingerprints changed")

    interventions = read_lines(candidate, f"hc-up-intervention-rank-{rank}.jsonl")
    if full:
        plan = json.loads((candidate / "observations" / f"hc-up-plan-rank-{rank}.json").read_text())
        plans = {item["rows"]: item for item in plan["full_intervention_plan"]}
        if len(interventions) != 6 or set(plans) != {2164, 2168, 2292}:
            raise ValueError("incomplete full HC-up intervention panel")
        for receipt in interventions:
            expected = plans[receipt["rows"]]
            if (receipt["rank"] != rank or receipt["start"] != expected["start"]
                    or receipt["updated_words"] != len(expected["updates"])
                    or receipt["stock_gate_sha256"] != expected["gate_sha256"]
                    or receipt["canonical_gate_sha256"] != expected["expected_gate_sha256"]):
                raise ValueError("full HC-up intervention differs from sealed plan")
        if len({item["canonical_gate_sha256"] for item in interventions}) != 1:
            raise ValueError("full HC-up canonical digest differs across geometries")
    elif len(interventions) != 2 or any(
        (r["rank"], r["rows"], r["start"], r["updated_words"]) != (rank, 2292, 128, 23)
        for r in interventions
    ):
        raise ValueError("unexpected HC-up intervention admissions")

    name = f"mixed-boundary-rank-{rank}.jsonl"
    left = read_lines(stock, name)
    right = read_lines(candidate, name)
    if len(left) != 1680 or len(right) != len(left):
        raise ValueError("incomplete outer boundary evidence")

    result = []
    for offset in range(0, len(left), 280):
        portion = list(zip(left[offset:offset + 280], right[offset:offset + 280], strict=True))
        for a, b in portion:
            if any(a[key] != b[key] for key in ("layer", "stage", "rows", "rank", "dtype", "row_shape")):
                raise ValueError("paired outer descriptors differ")
        rows = portion[0][0]["rows"]
        changed = [(a["layer"], a["stage"]) for a, b in portion if a["row_sha256"] != b["row_sha256"]]
        attention = next(i for i, (a, _) in enumerate(portion)
                         if a["layer"] == 0 and a["stage"] == "attention-input")
        blocks = compare_history(*portion[attention], span=span)
        if not full and rows != 2292 and (changed or blocks):
            raise ValueError("an untouched geometry changed")
        receipt = {"rows": rows, "changed_attention_input_blocks": blocks,
                   "first_sampled_boundary_change": changed[0] if changed else None,
                   "changed_sampled_boundaries": len(changed)}
        if full:
            relative = [(base["layer"], base["stage"])
                        for base, (_, item) in zip(right[:280], portion, strict=True)
                        if base["row_sha256"] != item["row_sha256"]]
            receipt["candidate_vs_solo_attention_input_blocks"] = compare_history(
                right[attention], portion[attention][1], span=span)
            receipt["candidate_vs_solo_first_sampled_change"] = relative[0] if relative else None
        result.append(receipt)
    return result


def assess_wire(stock, candidate, ranks, *, full=False):
    from assess_grouped_wire import comparisons

    geometry = [run["rows"] for run in ranks[0]]
    if geometry != [run["rows"] for run in ranks[1]]:
        raise ValueError("TP ranks disagree on request geometry")
    report = []
    for index, rows in enumerate(geometry):
        arm = "solo" if index < 3 else "grouped"
        file = f"{index % 3}.json"
        left = json.loads((stock / arm / file).read_bytes())
        right = json.loads((candidate / arm / file).read_bytes())
        if left.keys() != right.keys() or (not full and rows != 2292 and left != right):
            raise ValueError("an untouched wire changed")
        receipt = {"rows": rows, "arm": arm,
                   "roles": {role: comparisons([(left[role], right[role])])[0] for role in left}}
        if full:
            baseline = json.loads((candidate / "solo" / "0.json").read_bytes())["focal"]
            receipt["candidate_vs_solo_focal"] = comparisons([(baseline, right["focal"])])[0]
        report.append(receipt)
    return report


def assess_matched_m2292(stock, candidate, *, span=2049):
    """Diagnose retained M2292 pairs after the all-geometry gate stops."""
    from assess_grouped_wire import comparisons

    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        stock_taps = read_lines(stock, "attention-mix" + stem)
        candidate_taps = read_lines(candidate, "attention-mix" + stem)
        def matched_taps(records):
            return [{key: value for key, value in item.items() if key != "replay"}
                    for item in records if item["rows"] == 2292]

        stock_m2292 = matched_taps(stock_taps)
        if len(stock_m2292) != 8 or stock_m2292 != matched_taps(candidate_taps):
            raise ValueError("matched M2292 stock fingerprints differ")
        events = read_lines(candidate, "hc-up-intervention" + stem)
        if ([event["rows"] for event in events] != [2164, 2164, 2164, 2164, 2292, 2292]
                or len({event["canonical_gate_sha256"] for event in events}) != 1
                or not events[0]["canonical_gate_sha256"]):
            raise ValueError("unexpected scoped candidate intervention panel")
        left = read_lines(stock, "mixed-boundary" + stem)
        right = read_lines(candidate, "mixed-boundary" + stem)
        if len(left) != 1680 or len(right) != 1680:
            raise ValueError("incomplete scoped candidate boundary history")
        expected_candidate = [2164, 2164, 2164, 2164, 2292, 2292]
        expected_stock = expected_candidate if span == 2164 else [2164, 2164, 2164, 2168, 2292, 2292]
        for records, expected in ((left, expected_stock), (right, expected_candidate)):
            for i, rows in enumerate(expected):
                if any(item["rows"] != rows for item in records[i * 280:(i + 1) * 280]):
                    raise ValueError("scoped request-to-packed-geometry mismatch")
        base = right[:280]
        stage_index = next(i for i, item in enumerate(base)
                           if (item["layer"], item["stage"]) == (0, "attention-input"))
        result = []
        for sample in (4, 5):
            start = sample * 280
            frozen = left[start:start + 280]
            current = right[start:start + 280]
            for reference in (base, frozen):
                if any((a["layer"], a["stage"], a["rank"], a["dtype"], a["row_shape"])
                       != (b["layer"], b["stage"], b["rank"], b["dtype"], b["row_shape"])
                       for a, b in zip(reference, current, strict=True)):
                    raise ValueError("scoped boundary descriptors differ")
            result.append({
                "stock_vs_canonical_attention": compare_history(
                    frozen[stage_index], current[stage_index], span=span),
                "canonical_solo_vs_mixed_attention": compare_history(
                    base[stage_index], current[stage_index], span=span),
                "first_sampled_difference_by_position": {
                    pos: next(((a["layer"], a["stage"])
                               for a, b in zip(base, current, strict=True)
                               if a["row_sha256"][pos] != b["row_sha256"][pos]), None)
                    for pos in base[0]["row_sha256"]
                },
            })
        ranks.append({"rank": rank, "observations": result,
                      "canonical_gate_sha256": events[0]["canonical_gate_sha256"]})
    base = json.loads((candidate / "solo" / "0.json").read_bytes())["focal"]
    wire = []
    for i in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{i}.json").read_text())
                    for root in (stock, candidate)]
        wire.append({"sample": i,
                     "stock_vs_canonical": {role: comparisons([(old[role], new[role])])[0]
                                            for role in old},
                     "canonical_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "M2292 only; full geometry gate stopped", "ranks": ranks, "wire": wire}


def assess_ple_bridge(frozen, current, *, extra_layer0_history=False):
    """Locate layer-one drift after checking unchanged canonical execution."""
    stages = ("entry", "pending-output", "pending-injection", "post-combine", "post-ple",
              "attention-input", "attention-output")
    report = []
    checked_samples = (0, 1, 2, 4, 5)
    for sample in checked_samples:
        arm = "solo" if sample < 3 else "grouped"
        leaf = Path(arm) / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("layer-one observer changed the frozen matched wire")
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        original = read_lines(frozen, "mixed-boundary" + stem)
        observed = read_lines(current, "mixed-boundary" + stem)
        if len(original) != 1680 or len(observed) != 1680:
            raise ValueError("incomplete matched layer-one boundaries")
        for sample in checked_samples:
            start = sample * 280
            prior = original[start:start + 280]
            probe = observed[start:start + 280]
            if extra_layer0_history:
                probe = [{key: value for key, value in item.items() if key in baseline}
                         for baseline, item in zip(prior, probe, strict=True)]
            if prior != probe:
                raise ValueError("layer-one observer changed the frozen canonical trace")
        def matched_events(root, all_boundaries):
            events = read_lines(root, "hc-up-intervention" + stem)
            mid = all_boundaries[3 * 280]["rows"]
            if mid == 2168:
                skipped, = read_lines(root, "hc-up-unplanned" + stem)
                if skipped != {"rank": rank, "rows": 2168, "start": 4, "status": "stock-unplanned"}:
                    raise ValueError("unplanned geometry was not preserved as stock")
                expected = (2164, 2164, 2164, 2292, 2292)
            elif mid == 2164:
                expected = (2164, 2164, 2164, 2164, 2292, 2292)
            else:
                raise ValueError("unexpected unmatched geometry")
            if tuple(event["rows"] for event in events) != expected:
                raise ValueError("unexpected intervention geometry or receipt count")
            return events[:3] + events[-2:]

        cursor = observed[3 * 280]["rows"]
        if matched_events(frozen, original) != matched_events(current, observed):
            raise ValueError("matched canonical interventions differ")
        captures = read_lines(current, "layer1-ple-bridge" + stem)
        size = len(stages)
        geometries = (2164, 2164, 2164, cursor, 2292, 2292)
        if len(captures) != size * len(geometries):
            raise ValueError("incomplete layer-one trace panel")
        groups = []
        for i, rows in enumerate(geometries):
            group = captures[i * size:(i + 1) * size]
            if (tuple(item["stage"] for item in group) != stages
                    or any(item["rank"] != rank or item["rows"] != rows for item in group)):
                raise ValueError("invalid layer-one trace order or geometry")
            if i in checked_samples:
                groups.append(group)
        stock = groups[0]
        observations = []
        for group in groups:
            changed = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(stock, group, strict=True)}
            observations.append({"rows": group[0]["rows"], "changed_blocks": changed,
                                 "first_changed_stage": next((k for k, v in changed.items() if v), None)})
        report.append({"rank": rank, "observations": observations})
    return {"scope": "M2164 and M2292 after frozen complete-prompt layer-zero substitution",
            "frozen_matched_wire_preserved": True, "excluded_grouped_sample": 0, "ranks": report}


def assess_layer0_producers(frozen, current):
    """Compare ordered producer histories only on preserved matched wires."""
    bridge = assess_ple_bridge(frozen, current, extra_layer0_history=True)
    results = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        outer = read_lines(current, "mixed-boundary" + stem)
        records = read_lines(current, "mixed-gdn" + stem)
        gdn = []
        for record in records:
            stage = record["stage"]
            if stage == "input":
                gdn.append({})
            if not gdn or record["rank"] != rank or stage in gdn[-1]:
                raise ValueError("invalid GDN producer receipt sequence")
            gdn[-1][stage] = record
        if len(gdn) != 6:
            raise ValueError("incomplete GDN producer receipt set")
        operands = ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")
        observations = []
        for sample in (1, 2, 4, 5):
            offset = sample * 280
            geometry = outer[offset]["rows"]
            base = gdn[0]
            selected = gdn[sample]
            if (base["input"]["rows"] != 2164 or selected["input"]["rows"] != geometry
                    or any(row["rows"] != geometry for row in selected.values())):
                raise ValueError("GDN records do not match sampled geometry")
            ordered = {}
            for name in operands:
                if name in base and name in selected:
                    ordered[name] = compare_history(base[name], selected[name], span=2164)
                else:
                    ordered[name] = None
            base_outer = [row for row in outer[:280] if row["layer"] == 0]
            new_outer = [row for row in outer[offset:offset + 280] if row["layer"] == 0]
            layer0 = {a["stage"]: compare_history(a, b, span=2164)
                      for a, b in zip(base_outer, new_outer, strict=True)}
            observations.append({"sample": sample, "rows": geometry,
                                 "gdn_ordered_changes": ordered, "outer_changes": layer0})
        results.append({"rank": rank, "observations": observations})
    return {"scope": bridge["scope"], "frozen_matched_wire_preserved": True, "ranks": results}


def assess_layer0_mlp_mix(frozen, current):
    """Split the MLP mix delta into its executed operation boundaries."""
    producers = assess_layer0_producers(frozen, current)
    stages = ("combined", "normalized", "down", "silu", "up", "output")
    results = []
    for rank in producers["ranks"]:
        records = read_lines(current, f"layer0-mlp-mix-rank-{rank['rank']}.jsonl")
        if len(records) == 6 and all(item["stage"] == "fused-route" for item in records):
            results.append({"rank": rank["rank"], "route": "fused",
                            "observed_geometries": [item["rows"] for item in records]})
            continue
        if len(records) != 6 * len(stages):
            raise ValueError("missing or mixed layer-zero MLP mix route receipts")
        observations = []
        for row in rank["observations"]:
            sample = row["sample"]
            rows = row["rows"]
            size = len(stages)
            group = records[sample * size:(sample + 1) * size]
            if (tuple(item["stage"] for item in group) != stages
                    or any(item["rows"] != rows or item["rank"] != rank["rank"] for item in group)):
                raise ValueError("invalid layer-zero MLP mix geometry")
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(records[:size], group, strict=True)}
            if changes["output"] != row["outer_changes"]["mlp-input"]:
                raise ValueError("MLP mix output does not match model boundary")
            observations.append({"sample": sample, "rows": rows, "changed_blocks": changes,
                                 "first_difference": next((k for k, v in changes.items() if v), None)})
        results.append({"rank": rank["rank"], "route": "decomposed", "observations": observations})
    return {"scope": producers["scope"], "frozen_matched_wire_preserved": True, "ranks": results}


def assess_joint_layer0(frozen, current):
    """Measure a second sealed correction against the attention-only control."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    stages = ("combined", "normalized", "down", "silu", "up", "output")
    report = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old_outer = read_lines(frozen, "mixed-boundary" + stem)
        new_outer = read_lines(current, "mixed-boundary" + stem)
        old_taps = read_lines(frozen, "layer0-mlp-mix" + stem)
        new_taps = read_lines(current, "layer0-mlp-mix" + stem)
        if any(len(table) != expected for table, expected in (
            (old_outer, 1680), (new_outer, 1680), (old_taps, 36), (new_taps, 36)
        )):
            raise ValueError("incomplete joint HC-up trace")
        receipt = json.loads((current / "observations" / f"hc-up-mlp-plan-rank-{rank}.json").read_text())
        plans = {plan["rows"]: plan for plan in receipt["full_intervention_plan"]}
        if receipt["rank"] != rank or set(plans) != {2164, 2292}:
            raise ValueError("unexpected joint HC-up plan scope")
        admissions = read_lines(current, "hc-up-mlp-intervention" + stem)
        expected = (2164, 2164, 2164, 2292, 2292)
        if new_outer[3 * 280]["rows"] == 2164:
            expected = (2164, 2164, 2164, 2164, 2292, 2292)
        else:
            skipped, = read_lines(current, "hc-up-mlp-unplanned" + stem)
            if skipped != {"rank": rank, "rows": 2168, "start": 4, "status": "stock-unplanned"}:
                raise ValueError("unexpected unplanned MLP HC-up receipt")
        if tuple(event["rows"] for event in admissions) != expected:
            raise ValueError("unexpected joint HC-up admissions")
        for event in admissions:
            plan = plans[event["rows"]]
            if (event["rank"] != rank or event["start"] != plan["start"]
                    or event["updated_words"] != len(plan["updates"])
                    or event["stock_gate_sha256"] != plan["gate_sha256"]
                    or event["canonical_gate_sha256"] != plan["expected_gate_sha256"]):
                raise ValueError("joint HC-up intervention changed the sealed plan")
        if len({event["canonical_gate_sha256"] for event in admissions}) != 1:
            raise ValueError("MLP canonical HC-up outputs differ across geometries")

        observations = []
        for index in matched:
            start = index * 280
            ref = old_outer[start:start + 280]
            trial = new_outer[start:start + 280]
            # Up to, but excluding, the corrected MLP input.
            if ref[:5] != trial[:5]:
                raise ValueError("joint intervention changed the frozen upstream trace")
            size = len(stages)
            old_mix = old_taps[index * size:(index + 1) * size]
            new_mix = new_taps[index * size:(index + 1) * size]
            if (tuple(tap["stage"] for tap in new_mix) != stages
                    or any({k: v for k, v in a.items() if k != "replay"} != b
                           for a, b in zip(old_mix[:-1], new_mix[:-1], strict=True))):
                raise ValueError("joint intervention changed a frozen MLP operand or stock gate")
            mlp_input = compare_history(new_outer[5], trial[5], span=2164)
            mlp_output = compare_history(new_outer[6], trial[6], span=2164)
            observations.append({
                "sample": index, "rows": trial[0]["rows"],
                "mlp_input_drift_vs_joint_solo": mlp_input,
                "mlp_output_drift_vs_joint_solo": mlp_output,
                "first_sampled_difference_by_position": {
                    pos: next(((a["layer"], a["stage"])
                               for a, b in zip(new_outer[:280], trial, strict=True)
                               if a["row_sha256"][pos] != b["row_sha256"][pos]), None)
                    for pos in trial[0]["row_sha256"]
                },
            })
        report.append({"rank": rank, "observations": observations})
    base = json.loads((current / "solo" / "0.json").read_bytes())["focal"]
    wire = []
    for i in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{i}.json").read_text())
                    for root in (frozen, current)]
        wire.append({"sample": i,
                     "attention_only_vs_joint": {role: comparisons([(old[role], new[role])])[0]
                                                 for role in old},
                     "joint_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "joint diagnostic on the matched M2164/M2292 pair", "ranks": report, "wire": wire}


def assess_moe_branches(frozen, current, *, layer=0):
    """Compare the MoE operations that actually ran with tracing enabled."""
    matched = (0, 1, 2, 4, 5)
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("MoE branch tracing changed a matched response")
    report = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        before = read_lines(frozen, "mixed-boundary" + stem)
        after = read_lines(current, "mixed-boundary" + stem)
        if len(before) != 1680 or len(after) != 1680:
            raise ValueError("incomplete MoE boundary trace")
        for sample in matched:
            offset = sample * 280
            if before[offset:offset + 280] != after[offset:offset + 280]:
                raise ValueError("MoE tracing changed frozen matched boundary fingerprints")
        groups = []
        pending = []
        for item in read_lines(current, f"layer{layer}-moe" + stem):
            pending.append(item)
            if item["stage"] == "final-output":
                groups.append(pending)
                pending = []
        if pending or len(groups) != 6:
            raise ValueError("incomplete MoE branch observations")
        mlp_history = read_lines(current, "mlp-family-layer2" + stem) if layer == 2 else None
        if mlp_history is not None and len(mlp_history) != 48:
            raise ValueError("incomplete layer-two MLP histories for MoE custody")
        observations = []
        for sample in matched:
            group = groups[sample]
            rows = after[sample * 280]["rows"]
            if any(item["rank"] != rank or item["rows"] != rows for item in group):
                raise ValueError("MoE branch receipt has wrong rank or packing")
            if [item["stage"] for item in group] != [item["stage"] for item in groups[0]]:
                raise ValueError("MoE tracing observed different module coverage")
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(groups[0], group, strict=True)}
            if mlp_history is not None:
                first_input, last_input = mlp_history[6], mlp_history[sample * 8 + 6]
                first_output, last_output = mlp_history[7], mlp_history[sample * 8 + 7]
                if (first_input["stage"] != "combine-output" or last_input["stage"] != "combine-output"
                        or first_output["stage"] != "mlp-output" or last_output["stage"] != "mlp-output"):
                    raise ValueError("layer-two MLP histories identify the wrong stages")
                if compare_history(first_input, last_input, span=2164):
                    raise ValueError("layer-two MoE inputs differ")
            else:
                output_index, = (i for i, row in enumerate(after[:280])
                                 if row["layer"] == layer and row["stage"] == "mlp-output")
                first_output, last_output = after[output_index], after[sample * 280 + output_index]
                if layer in (1, 3, 4):
                    input_index, = (i for i, row in enumerate(after[:280])
                                    if row["layer"] == layer and row["stage"] == "mlp-input")
                    if compare_history(after[input_index], after[sample * 280 + input_index], span=2164):
                        raise ValueError(f"layer-{layer} MoE inputs differ")
            if layer == 4:
                events = {r["stage"]: r for r in group}
                if (events["router-input"]["history"] != after[sample * 280 + input_index]["history"]
                        or events["final-output"]["history"] != last_output["history"]):
                    raise ValueError("layer-four MoE input or final output differs from decoder custody")
            boundary = compare_history(first_output, last_output, span=2164)
            if changes["final-output"] != boundary:
                raise ValueError("MoE final output disagrees with the decoder boundary")
            observations.append({"sample": sample, "rows": rows, "changed_blocks": changes,
                                 "first_difference": next((k for k, v in changes.items() if v), None)})
        report.append({"rank": rank, "observations": observations})
    return {"scope": f"matched M2164/M2292 layer-{layer} joint HC-up input",
            "matched_observer_fidelity": True, "ranks": report}


def assess_moe_joint(frozen, current):
    """Verify the three sealed MoE substitutions before comparing downstream behavior."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        records = read_lines(current, "moe-projection-intervention" + stem)
        receipt = json.loads((current / "observations" / f"moe-projection-plan-rank-{rank}.json").read_text())
        sites = {item["site"]: item for item in receipt["sites"]}
        if receipt["rank"] != rank or set(sites) != {"router", "shared-down_proj", "shared-gate"}:
            raise ValueError("unexpected MoE correction scope")
        before = read_lines(frozen, "mixed-boundary" + stem)
        after = read_lines(current, "mixed-boundary" + stem)
        if len(before) != 1680 or len(after) != 1680:
            raise ValueError("incomplete joint MoE decoder receipts")
        geometries = tuple(after[i * 280]["rows"] for i in range(6))
        if geometries not in ((2164, 2164, 2164, 2164, 2292, 2292),
                               (2164, 2164, 2164, 2168, 2292, 2292)):
            raise ValueError("unexpected joint MoE request cohort")
        expected = tuple(rows for rows in geometries if rows != 2168)
        for name, site in sites.items():
            events = [event for event in records if event["stage"] == name]
            if tuple(event["rows"] for event in events) != expected:
                raise ValueError("incorrect joint MoE admission count")
            plans = {plan["rows"]: plan for plan in site["full_intervention_plan"]}
            for event in events:
                plan = plans[event["rows"]]
                want = {"rank": rank, "rows": plan["rows"], "start": plan["start"], "stage": name,
                        "updated_words": len(plan["updates"]), "weight_sha256": site["weight_sha256"],
                        "stock_output_sha256": plan["gate_sha256"],
                        "canonical_output_sha256": plan["expected_gate_sha256"]}
                if event != want:
                    raise ValueError("joint MoE admission differs from its sealed plan")
            if len({event["canonical_output_sha256"] for event in events}) != 1:
                raise ValueError("MoE projection canonical outputs differ across geometries")
        if len(records) != len(expected) * len(sites):
            raise ValueError("unexpected MoE projection admissions")

        bridge = read_lines(current, "layer1-ple-bridge" + stem)
        bridge_stages = ("entry", "pending-output", "pending-injection", "post-combine", "post-ple",
                         "attention-input", "attention-output")
        size = len(bridge_stages)
        if len(bridge) != 6 * size:
            raise ValueError("incomplete PLE bridge after joint MoE")
        for sample, rows in enumerate(geometries):
            group = bridge[sample * size:(sample + 1) * size]
            if (tuple(item["stage"] for item in group) != bridge_stages
                    or any(item["rank"] != rank or item["rows"] != rows for item in group)):
                raise ValueError("PLE bridge witness does not match joint geometry")
        observations = []
        for sample in matched:
            offset = sample * 280
            left = before[offset:offset + 280]
            right = after[offset:offset + 280]
            if left[:6] != right[:6]:
                raise ValueError("joint MoE substitution changed a frozen upstream boundary")
            changes = compare_history(after[6], right[6], span=2164)
            group = bridge[sample * size:(sample + 1) * size]
            ple_changes = {a["stage"]: compare_history(a, b, span=2164)
                           for a, b in zip(bridge[:size], group, strict=True)}
            observations.append({
                "sample": sample, "rows": geometries[sample],
                "mlp_output_drift_vs_solo": changes,
                "ple_bridge_changed_blocks": ple_changes,
                "first_ple_bridge_difference": next((k for k, v in ple_changes.items() if v), None),
                "first_sampled_difference_by_position": {
                    pos: next(((a["layer"], a["stage"])
                               for a, b in zip(after[:280], right, strict=True)
                               if a["row_sha256"][pos] != b["row_sha256"][pos]), None)
                    for pos in right[0]["row_sha256"]
                },
            })
        ranks.append({"rank": rank, "observations": observations})
    base = json.loads((current / "solo" / "0.json").read_bytes())["focal"]
    wire = []
    for i in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{i}.json").read_text())
                    for root in (frozen, current)]
        wire.append({"sample": i,
                     "prior_vs_joint": {role: comparisons([(old[role], new[role])])[0] for role in old},
                     "joint_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "Three exact MoE projections on matched joint HC-up input",
            "ranks": ranks, "wire": wire}


def assess_ple_operations(frozen, current):
    """Locate PLE drift only after preserving the matched joint correction."""
    stages = ("token-ids", "lookup", "dequantized", "kv-projection", "gate",
              "conv-input", "conv-residual-output")
    matched = (0, 1, 2, 4, 5)
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("PLE operation trace changed a matched frozen response")
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old = read_lines(frozen, "layer1-ple-bridge" + stem)
        new = read_lines(current, "layer1-ple-bridge" + stem)
        internals = read_lines(current, "layer1-ple-internal" + stem)
        size = len(stages)
        if any(len(table) != 6 * size for table in (old, new, internals)):
            raise ValueError("incomplete PLE trace")
        baseline = internals[:size]
        observations = []
        for sample in matched:
            start = sample * size
            bridge = new[start:start + size]
            group = internals[start:start + size]
            rows = 2164 if sample < 3 else 2292
            if bridge != old[start:start + size]:
                raise ValueError("PLE tracing changed frozen bridge fingerprints")
            if (tuple(item["stage"] for item in group) != stages
                    or any(item["rank"] != rank or item["rows"] != rows for item in group)):
                raise ValueError("PLE operation trace has wrong geometry or order")
            changed = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(baseline, group, strict=True)}
            post_ple = next(item for item in bridge if item["stage"] == "post-ple")
            if group[-1]["history"] != post_ple["history"]:
                raise ValueError("PLE terminal output differs from the model observation")
            observations.append({"sample": sample, "rows": rows, "changed_blocks": changed,
                                 "first_difference": next((k for k, v in changed.items() if v), None)})
        ranks.append({"rank": rank, "observations": observations})
    return {"scope": "matched M2164/M2292 after both HC-up and all three MoE corrections",
            "matched_wire_preserved": True, "ranks": ranks}


def assess_ple_joint(frozen, current):
    """Measure live PLE substitution with the complete layer-zero corrections."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    results = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        before = read_lines(frozen, "layer1-ple-internal" + stem)
        after = read_lines(current, "layer1-ple-internal" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        if len(before) != 42 or len(after) != 42 or len(decoder) != 1680:
            raise ValueError("incomplete PLE intervention observations")
        receipt = json.loads((current / "observations" / f"ple-kv-plan-rank-{rank}.json").read_text())
        plans = {p["rows"]: p for p in receipt["full_intervention_plan"]}
        if receipt["rank"] != rank or set(plans) != {2164, 2292}:
            raise ValueError("unexpected PLE plan scope")
        events = read_lines(current, "ple-kv-intervention" + stem)
        geometries = tuple(after[i * 7]["rows"] for i in range(6))
        if geometries not in ((2164, 2164, 2164, 2164, 2292, 2292),
                               (2164, 2164, 2164, 2168, 2292, 2292)):
            raise ValueError("unexpected PLE intervention cohort")
        if tuple(event["rows"] for event in events) != tuple(rows for rows in geometries if rows != 2168):
            raise ValueError("unexpected PLE intervention admissions")
        for event in events:
            plan = plans[event["rows"]]
            expected = {"rank": rank, "rows": plan["rows"], "start": plan["start"],
                        "updated_words": len(plan["updates"]), "stock_output_sha256": plan["gate_sha256"],
                        "canonical_output_sha256": plan["expected_gate_sha256"]}
            if event != expected:
                raise ValueError("PLE intervention differs from its sealed plan")
        if len({event["canonical_output_sha256"] for event in events}) != 1:
            raise ValueError("PLE canonical outputs differ across retained geometries")

        observations = []
        for sample in matched:
            offset = sample * 7
            original = [{k: v for k, v in item.items() if k not in {"operand", "focal_start"}}
                        for item in before[offset:offset + 4]]
            if original != after[offset:offset + 4]:
                raise ValueError("PLE intervention changed original upstream or stock projection receipts")
            downstream = {a["stage"]: compare_history(a, b, span=2164)
                          for a, b in zip(after[4:7], after[offset + 4:offset + 7], strict=True)}
            base = decoder[:280]
            trial = decoder[sample * 280:(sample + 1) * 280]
            observations.append({"sample": sample, "rows": geometries[sample],
                                 "ple_downstream_changes": downstream,
                                 "first_sampled_difference_by_position": {
                                     pos: next(((a["layer"], a["stage"])
                                                for a, b in zip(base, trial, strict=True)
                                                if a["row_sha256"][pos] != b["row_sha256"][pos]), None)
                                     for pos in base[0]["row_sha256"]}})
        results.append({"rank": rank, "observations": observations})

    base = json.loads((current / "solo" / "0.json").read_bytes())["focal"]
    wire = []
    for i in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{i}.json").read_text())
                    for root in (frozen, current)]
        wire.append({"sample": i,
                     "prior_vs_joint": {role: comparisons([(old[role], new[role])])[0] for role in old},
                     "joint_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "Sealed PLE projection on matched corrected M2164/M2292", "ranks": results, "wire": wire}


def assess_layer1_attention_mix(frozen, current):
    """Locate layer-one HC drift on the immutable joint PLE witness."""
    matched = (0, 1, 2, 4, 5)
    stages = ("hc-normalized", "hc-down", "hc-silu", "hc-up")
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("layer-one HC tracing changed a frozen matched response")
    report = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old = read_lines(frozen, "layer1-ple-bridge" + stem)
        new = read_lines(current, "layer1-ple-bridge" + stem)
        records = read_lines(current, "layer1-attention-mix" + stem)
        if len(old) != 42 or len(new) != 42 or len(records) != 24:
            raise ValueError("incomplete layer-one HC observations")
        observations = []
        for sample in matched:
            first = sample * 7
            if new[first:first + 7] != old[first:first + 7]:
                raise ValueError("layer-one HC observer altered the frozen bridge")
            begin = sample * len(stages)
            group = records[begin:begin + len(stages)]
            rows = 2164 if sample < 3 else 2292
            if tuple(x["stage"] for x in group) != stages or any(
                (x["rank"], x["layer"], x["rows"]) != (rank, 1, rows) for x in group
            ):
                raise ValueError("layer-one HC tap has incorrect rank, layer, or geometry")
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(records[:len(stages)], group, strict=True)}
            observations.append({"sample": sample, "rows": rows, "changed_blocks": changes,
                                 "first_difference": next((k for k, v in changes.items() if v), None)})
        report.append({"rank": rank, "observations": observations})
    return {"scope": "layer-one attention HC after the joint layer-zero and PLE corrections",
            "matched_wire_preserved": True, "ranks": report}


def assess_layer1_hc_joint(frozen, current):
    """Verify the layer-one canonical projection and expose its next GDN boundary."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    results = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old = read_lines(frozen, "layer1-attention-mix" + stem)
        new = read_lines(current, "layer1-attention-mix" + stem)
        bridge = read_lines(current, "layer1-ple-bridge" + stem)
        old_bridge = read_lines(frozen, "layer1-ple-bridge" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        if tuple(map(len, (old, new, bridge, old_bridge, decoder))) != (24, 24, 42, 42, 1680):
            raise ValueError("incomplete layer-one HC joint receipts")
        ranks = json.loads((current / "observations" / f"hc-up-layer1-plan-rank-{rank}.json").read_text())
        plans = {plan["rows"]: plan for plan in ranks["full_intervention_plan"]}
        events = read_lines(current, "hc-up-layer1-intervention" + stem)
        geometries = tuple(new[i * 4]["rows"] for i in range(6))
        if (ranks["rank"] != rank or set(plans) != {2164, 2292}
                or geometries not in ((2164, 2164, 2164, 2164, 2292, 2292),
                                      (2164, 2164, 2164, 2168, 2292, 2292))):
            raise ValueError("unexpected layer-one joint scope")
        if tuple(e["rows"] for e in events) != tuple(m for m in geometries if m != 2168):
            raise ValueError("layer-one HC intervention admits unexpected geometry")
        for event in events:
            plan = plans[event["rows"]]
            if event != {"rank": rank, "rows": plan["rows"], "start": plan["start"],
                         "updated_words": len(plan["updates"]),
                         "stock_gate_sha256": plan["gate_sha256"],
                         "canonical_gate_sha256": plan["expected_gate_sha256"]}:
                raise ValueError("layer-one HC readback differs from its exact plan")
        if len({e["canonical_gate_sha256"] for e in events}) != 1:
            raise ValueError("layer-one canonical gate differs across geometry")

        gdn = []
        for row in read_lines(current, "layer1-mixed-gdn" + stem):
            if row["stage"] == "input":
                gdn.append({})
            if not gdn or row["rank"] != rank or row["stage"] in gdn[-1]:
                raise ValueError("invalid layer-one GDN receipt sequence")
            gdn[-1][row["stage"]] = row
        if len(gdn) != 6:
            raise ValueError("incomplete layer-one GDN comparison")

        comparisons_by_sample = []
        for sample in matched:
            index = sample * 4
            stock = [{k: v for k, v in row.items() if k != "replay"} for row in old[index:index + 4]]
            if stock != new[index:index + 4]:
                raise ValueError("layer-one HC correction changed frozen stock projection inputs")
            index = sample * 7
            trial_bridge = bridge[index:index + 7]
            if old_bridge[index:index + 5] != trial_bridge[:5]:
                raise ValueError("layer-one HC correction changed frozen PLE inputs")
            changed_bridge = {a["stage"]: compare_history(a, b, span=2164)
                              for a, b in zip(bridge[:7], trial_bridge, strict=True)}
            changed_gdn = {}
            for name in ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized"):
                left = gdn[0].get(name)
                right = gdn[sample].get(name)
                changed_gdn[name] = None if left is None or right is None else compare_history(
                    left, right, span=2164)
            trial = decoder[sample * 280:(sample + 1) * 280]
            comparisons_by_sample.append({"sample": sample, "rows": geometries[sample],
                "bridge_changes": changed_bridge, "gdn_changes": changed_gdn,
                "first_sampled_difference_by_position": {
                    pos: next(((a["layer"], a["stage"])
                               for a, b in zip(decoder[:280], trial, strict=True)
                               if a["row_sha256"][pos] != b["row_sha256"][pos]), None)
                    for pos in trial[0]["row_sha256"]}})
        results.append({"rank": rank, "observations": comparisons_by_sample})
    base = json.loads((current / "solo" / "0.json").read_bytes())["focal"]
    wire = []
    for i in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{i}.json").read_text())
                    for root in (frozen, current)]
        wire.append({"sample": i,
                     "prior_vs_joint": {role: comparisons([(old[role], new[role])])[0] for role in old},
                     "joint_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "sealed layer-one HC-up and bounded GDN observations", "ranks": results, "wire": wire}


def assess_layer1_mlp_mix(frozen, current):
    """Read full MLP and layer-two histories after verifying observer fidelity."""
    matched = (0, 1, 2, 4, 5)
    stages = ("combined", "normalized", "down", "silu", "up", "output")
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("layer-one MLP observer changed a frozen matched wire")
    report = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old = read_lines(frozen, "mixed-boundary" + stem)
        new = read_lines(current, "mixed-boundary" + stem)
        mix = read_lines(current, "layer1-mlp-mix" + stem)
        if (len(old), len(new), len(mix)) != (1680, 1680, 36):
            raise ValueError("incomplete layer-one MLP observer receipts")
        observed = []
        for sample in matched:
            offset = sample * 280
            prior = old[offset:offset + 280]
            trial = new[offset:offset + 280]
            if prior != [{k: row[k] for k in previous}
                         for previous, row in zip(prior, trial, strict=True)]:
                raise ValueError("layer-one MLP observer changed frozen decoder fingerprints")
            rows = 2164 if sample < 3 else 2292
            index = sample * len(stages)
            scope = mix[index:index + len(stages)]
            if (tuple(x["stage"] for x in scope) != stages
                    or any((x["rank"], x["layer"], x["rows"]) != (rank, 1, rows) for x in scope)):
                raise ValueError("unexpected MLP mix geometry or operation coverage")
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(mix[:len(stages)], scope, strict=True)}
            downstream = {f"{a['layer']}:{a['stage']}": compare_history(a, b, span=2164)
                          for a, b in zip(new[:280], trial, strict=True)
                          if a["layer"] in (1, 2) and "history" in a}
            if changes["output"] != downstream["1:mlp-input"]:
                raise ValueError("MLP mix output change disagrees with decoder input")
            observed.append({"sample": sample, "rows": rows, "mix_changes": changes,
                             "downstream_changes": downstream,
                             "first_difference": next((k for k, v in changes.items() if v), None)})
        report.append({"rank": rank, "observations": observed})
    return {"scope": "layer-one MLP with all prior exact substitutions", "ranks": report}

def assess_layer1_mlp_joint(frozen, current):
    """Verify the sealed MLP gate, then compare downstream full-prompt histories."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    results = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        mix = read_lines(current, "layer1-mlp-mix" + stem)
        stock = read_lines(frozen, "layer1-mlp-mix" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        events = read_lines(current, "hc-up-layer1-mlp-intervention" + stem)
        receipt = json.loads((current / "observations" / f"hc-up-layer1-mlp-plan-rank-{rank}.json").read_text())
        plans = {plan["rows"]: plan for plan in receipt["full_intervention_plan"]}
        geometries = tuple(mix[i]["rows"] for i in range(0, len(mix), 6))
        if (receipt["rank"] != rank or set(plans) != {2164, 2292}
                or len({p["expected_gate_sha256"] for p in plans.values()}) != 1
                or (len(mix), len(stock), len(decoder)) != (36, 36, 1680)
                or geometries not in ((2164, 2164, 2164, 2164, 2292, 2292),
                                      (2164, 2164, 2164, 2168, 2292, 2292))
                or tuple(e["rows"] for e in events) != tuple(m for m in geometries if m != 2168)):
            raise ValueError("incomplete or inconsistent sealed MLP receipts")
        observations = []
        by_sample = dict(zip((i for i, m in enumerate(geometries) if m != 2168), events, strict=True))
        for sample in matched:
            event = by_sample[sample]
            rows = geometries[sample]
            plan = plans[rows]
            if event != {"rank": rank, "rows": rows, "start": plan["start"],
                         "updated_words": len(plan["updates"]),
                         "stock_gate_sha256": plan["gate_sha256"],
                         "canonical_gate_sha256": plan["expected_gate_sha256"]}:
                raise ValueError("unexpected MLP projection readback")
            start = sample * 6
            before = [{k: v for k, v in row.items() if k != "replay"} for row in stock[start:start + 5]]
            if before != mix[start:start + 5]:
                raise ValueError("MLP intervention changed frozen upstream operations")
            earlier = decoder[:280]
            trial = decoder[sample * 280:(sample + 1) * 280]
            downstream = {f"{a['layer']}:{a['stage']}": compare_history(a, b, span=2164)
                          for a, b in zip(earlier, trial, strict=True) if a["layer"] in (1, 2) and "history" in a}
            observations.append({"sample": sample, "rows": rows, "downstream_changes": downstream})
        results.append({"rank": rank, "observations": observations})
    base = json.loads((current / "solo" / "0.json").read_text())["focal"]
    wire = []
    for sample in (1, 2):
        old, new = [json.loads((root / "grouped" / f"{sample}.json").read_text())
                    for root in (frozen, current)]
        wire.append({"sample": sample,
                     "prior_vs_joint": {role: comparisons([(old[role], new[role])])[0] for role in old},
                     "joint_solo_vs_mixed": comparisons([(base, new["focal"])])[0]})
    return {"scope": "sealed layer-one MLP, matched M2164/M2292", "ranks": results, "wire": wire}


def assess_layer1_moe_joint(frozen, current):
    """Validate both projection readbacks before testing downstream parity."""
    from assess_grouped_wire import comparisons

    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        prior = read_lines(frozen, "mixed-boundary" + stem)
        trial = read_lines(current, "mixed-boundary" + stem)
        events = read_lines(current, "layer1-moe-projection-intervention" + stem)
        receipt = json.loads((current / "observations" / f"layer1-moe-projection-plan-rank-{rank}.json").read_text())
        by_site = {site["site"]: site for site in receipt["sites"]}
        if (len(prior) != 1680 or len(trial) != 1680 or receipt["rank"] != rank
                or set(by_site) != {"router", "shared-down_proj"}):
            raise ValueError("unexpected layer-one MoE diagnostic coverage")
        geometries = tuple(trial[i]["rows"] for i in range(0, 1680, 280))
        if (geometries[:3] != (2164,) * 3 or geometries[3] not in (2164, 2168, 2292)
                or geometries[4:] != (2292, 2292)):
            raise ValueError("unexpected matched layer-one MoE geometries")
        if len(events) != 2 * sum(rows != 2168 for rows in geometries):
            raise ValueError("missing MoE intervention readbacks")
        for i, rows in enumerate(rows for rows in geometries if rows != 2168):
            pair = events[2 * i:2 * i + 2]
            if {event["stage"] for event in pair} != set(by_site):
                raise ValueError("missing or duplicated MoE site")
            for event in pair:
                site = by_site[event["stage"]]
                plan, = (p for p in site["full_intervention_plan"] if p["rows"] == rows)
                if event != {"rank": rank, "rows": rows, "start": plan["start"], "stage": site["site"],
                             "updated_words": len(plan["updates"]), "weight_sha256": site["weight_sha256"],
                             "stock_output_sha256": plan["gate_sha256"],
                             "canonical_output_sha256": plan["expected_gate_sha256"]}:
                    raise ValueError("MoE readback differs from sealed weights or outputs")
        observations = []
        for sample in (0, 1, 2, 4, 5):
            offset = sample * 280
            downstream = {}
            for a, b, stock in zip(trial[:280], trial[offset:offset + 280], prior[offset:offset + 280], strict=True):
                key = (a["layer"], a["stage"])
                if key == (1, "mlp-input") and (compare_history(stock, b, span=2164)
                                                  or compare_history(a, b, span=2164)):
                    raise ValueError("layer-one MoE input fails exact parity")
                if key in {(1, "mlp-output"), (2, "entry"), (2, "attention-input"), (2, "attention-output")}:
                    downstream[f"{key[0]}:{key[1]}"] = compare_history(a, b, span=2164)
            if len(downstream) != 4:
                raise ValueError("incomplete downstream comparison")
            observations.append({"sample": sample, "rows": geometries[sample], "downstream_changes": downstream})
        ranks.append({"rank": rank, "observations": observations})
    solo = json.loads((current / "solo" / "0.json").read_text())["focal"]
    wire = []
    for sample in (1, 2):
        prior, trial = [json.loads((root / "grouped" / f"{sample}.json").read_text())
                        for root in (frozen, current)]
        wire.append({"sample": sample, "peer": comparisons([(prior["peer"], trial["peer"])])[0],
                     "joint_solo_vs_mixed": comparisons([(solo, trial["focal"])])[0]})
    return {"scope": "matched layer-one canonical router and shared down", "ranks": ranks, "wire": wire}


def assess_attention_family(frozen, current):
    """Localize the first changed stage and preserve upstream operand context."""
    matched = (0, 1, 2, 4, 5)
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("attention observer changed a frozen matched response")
    checked = []
    for rank in (0, 1):
        prior = read_lines(frozen, f"mixed-boundary-rank-{rank}.jsonl")
        current_decoder = read_lines(current, f"mixed-boundary-rank-{rank}.jsonl")
        if len(prior) != 1680 or len(current_decoder) != 1680:
            raise ValueError("incomplete decoder fidelity witnesses")
        for sample in matched:
            start = sample * 280
            if prior[start:start + 280] != current_decoder[start:start + 280]:
                raise ValueError("attention observer changed a frozen decoder boundary")
        for layer in (2, 3):
            groups = []
            for event in read_lines(current, f"attention-family-layer{layer}-rank-{rank}.jsonl"):
                if event["stage"] == "entry":
                    groups.append([])
                if not groups or (event["layer"], event["rank"]) != (layer, rank):
                    raise ValueError("unexpected attention-family event owner")
                groups[-1].append(event)
            stages = [e["stage"] for e in groups[0]] if groups else []
            if (len(groups) != 6 or len(stages) != len(set(stages))
                    or stages[-2:] != ["attention-input", "attention-output"]
                    or any([e["stage"] for e in group] != stages for group in groups)):
                raise ValueError("incomplete attention-family stage sequence")
            observations = []
            for sample in matched:
                rows = 2164 if sample < 3 else 2292
                if any(event["rows"] != rows for event in groups[sample]):
                    raise ValueError("attention-family event packing changed")
                changes = {a["stage"]: compare_history(a, b, span=2164)
                           for a, b in zip(groups[0], groups[sample], strict=True)}
                observations.append({"sample": sample, "rows": rows, "changes": changes,
                                     "first_difference": next((k for k, v in changes.items() if v), None)})
            checked.append({"rank": rank, "layer": layer, "observations": observations})
    return {"scope": "passive attention family M2164/M2292, frozen matched wires", "sites": checked}


def assess_layer2_attention_joint(frozen, current):
    """Validate the combine-site gate and report the next divergent operation."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        plan_receipt = json.loads((current / "observations"
                                  / f"hc-up-layer2-attention-plan-rank-{rank}.json").read_text())
        plans = {p["rows"]: p for p in plan_receipt["full_intervention_plan"]}
        if (plan_receipt["rank"] != rank or set(plans) != {2164, 2292}
                or len({p["expected_gate_sha256"] for p in plans.values()}) != 1):
            raise ValueError("invalid sealed attention combine plan")
        decoder = read_lines(current, "mixed-boundary" + stem)
        geometries = tuple(decoder[i]["rows"] for i in range(0, len(decoder), 280))
        events = read_lines(current, "hc-up-layer2-attention-intervention" + stem)
        if (len(decoder) != 1680 or geometries[:3] != (2164,) * 3
                or geometries[3] not in (2164, 2168, 2292) or geometries[4:] != (2292, 2292)
                or tuple(e["rows"] for e in events) != tuple(m for m in geometries if m != 2168)):
            raise ValueError("incomplete attention combine interventions")
        for event in events:
            plan = plans[event["rows"]]
            if event != {"rank": rank, "rows": plan["rows"], "start": plan["start"],
                         "updated_words": len(plan["updates"]), "stock_gate_sha256": plan["gate_sha256"],
                         "canonical_gate_sha256": plan["expected_gate_sha256"]}:
                raise ValueError("attention combine readback differs from sealed plan")
        differences = []
        for layer in (2, 3):
            previous = read_lines(frozen, f"attention-family-layer{layer}" + stem)
            observed = read_lines(current, f"attention-family-layer{layer}" + stem)
            stage_count = len(previous) // 6
            if len(previous) != len(observed) or len(observed) % 6 or stage_count < 3:
                raise ValueError("incomplete attention family interventions")
            stages = [e["stage"] for e in previous[:stage_count]]
            upstream = stages.index("combine-up") + 1 if layer == 2 else 0
            for sample in matched:
                start = sample * stage_count
                old = previous[start:start + stage_count]
                trial = observed[start:start + stage_count]
                rows = geometries[sample]
                if ([e["stage"] for e in trial] != stages
                        or any((e["rows"], e["rank"], e["layer"]) != (rows, rank, layer) for e in trial)
                        or [{k: v for k, v in e.items() if k != "replay"} for e in old[:upstream]]
                           != trial[:upstream]):
                    raise ValueError("attention combine changed its sealed upstream witness")
                changes = {a["stage"]: compare_history(a, b, span=2164)
                           for a, b in zip(observed[:stage_count], trial, strict=True)}
                differences.append({"layer": layer, "sample": sample, "rows": rows, "changes": changes})
        ranks.append({"rank": rank, "attention": differences})
    solo = json.loads((current / "solo" / "0.json").read_text())["focal"]
    wire = []
    for sample in (1, 2):
        prior, trial = [json.loads((root / "grouped" / f"{sample}.json").read_text())
                        for root in (frozen, current)]
        wire.append({"sample": sample, "peer": comparisons([(prior["peer"], trial["peer"])])[0],
                     "joint_solo_vs_mixed": comparisons([(solo, trial["focal"])])[0]})
    return {"scope": "sealed layer-two attention combine HC-up", "ranks": ranks, "wire": wire}


def assess_layer2_gdn_family(frozen, current, *, intervened=False):
    """Compare the GDN stages reached with exact layer-two inputs."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    stages = ("input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if not intervened and (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("layer-two GDN tracing changed a frozen matched response")
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        old = read_lines(frozen, "mixed-boundary" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        if len(old) != 1680 or len(decoder) != 1680:
            raise ValueError("incomplete layer-two GDN decoder receipt")
        groups = []
        for record in read_lines(current, "layer2-mixed-gdn" + stem):
            if record["stage"] == "input":
                groups.append({})
            if (not groups or record["rank"] != rank or record["stage"] in groups[-1]
                    or record["stage"] not in stages):
                raise ValueError("invalid layer-two GDN trace stage ownership or order")
            groups[-1][record["stage"]] = record
        if len(groups) != 6:
            raise ValueError("missing layer-two GDN execution")
        if intervened:
            events = read_lines(current, "layer2-gdn-qkvz-intervention" + stem)
            receipt = json.loads((current / "observations" / f"layer2-gdn-qkvz-plan-rank-{rank}.json").read_text())
            geometry = tuple(group["input"]["rows"] for group in groups)
            if (receipt["rank"] != rank or geometry[:3] != (2164,) * 3 or geometry[4:] != (2292, 2292)
                    or tuple(e["rows"] for e in events) != tuple(m for m in geometry if m != 2168)):
                raise ValueError("QKVZ certified readbacks have wrong geometry scope")
            plans = {entry["rows"]: entry for entry in receipt["geometries"]}
            for event in events:
                if (event["rank"] != rank or event["start"] != plans[event["rows"]]["start"]
                        or event["canonical_focal_sha256"] != receipt["canonical_focal_sha256"]
                        or not 0 < event["planned_workspace_bytes"] <= 128 * 1024**2):
                    raise ValueError("QKVZ certified readback differs from sealed reference")
        observations = []
        for sample in matched:
            offset = sample * 280
            rows = 2164 if sample < 3 else 2292
            prior = old[offset:offset + 280]
            trial = decoder[offset:offset + 280]
            stop = next(i + 1 for i, event in enumerate(trial)
                        if (event["layer"], event["stage"]) == (2, "attention-input"))
            if prior[:stop] != trial[:stop] or (not intervened and prior != trial):
                raise ValueError("GDN tracing changed a frozen matched decoder receipt")
            group = groups[sample]
            if tuple(group) != stages or any(record["rows"] != rows for record in group.values()):
                raise ValueError("incomplete or unexpected matched GDN stages")
            changes = {name: compare_history(groups[0][name], group[name], span=2164) for name in stages}
            attention_input, = (r for r in trial if r["layer"] == 2 and r["stage"] == "attention-input")
            attention_output, = (r for r in trial if r["layer"] == 2 and r["stage"] == "attention-output")
            baseline_output, = (r for r in decoder[:280]
                                 if r["layer"] == 2 and r["stage"] == "attention-output")
            if changes["input"] or compare_history(dict(attention_input, stage="input"), group["input"], span=2164):
                raise ValueError("layer-two GDN does not have exact upstream input")
            changes["output"] = compare_history(baseline_output, attention_output, span=2164)
            if intervened:
                # The pre-mutation QKVZ sighting still records stock divergence.
                changes.pop("qkvz")
            observations.append({"sample": sample, "rows": rows, "changes": changes,
                                 "first_difference": next((k for k, v in changes.items() if v), None)})
        ranks.append({"rank": rank, "observations": observations})
    wire = []
    if intervened:
        solo = json.loads((current / "solo" / "0.json").read_text())["focal"]
        for sample in (1, 2):
            left, right = [json.loads((path / "grouped" / f"{sample}.json").read_text())
                           for path in (frozen, current)]
            wire.append({"sample": sample, "peer": comparisons([(left["peer"], right["peer"])])[0],
                         "solo_vs_mixed": comparisons([(solo, right["focal"])])[0]})
    return {"scope": "layer-two GDN M2164/M2292", "intervened": intervened, "ranks": ranks, "wire": wire}


def assess_layer2_mlp_family(frozen, current, *, intervened=False):
    """Localize the next layer-two difference after certified GDN output parity."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    for sample in matched:
        leaf = Path("solo" if sample < 3 else "grouped") / f"{sample % 3}.json"
        if not intervened and (frozen / leaf).read_bytes() != (current / leaf).read_bytes():
            raise ValueError("layer-two MLP observer changed a frozen response")
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        prior = read_lines(frozen, "mixed-boundary" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        if len(prior) != 1680 or len(decoder) != 1680:
            raise ValueError("missing frozen decoder fingerprints")
        mix = read_lines(current, "mlp-family-layer2" + stem)
        stages = ("entry", "combine-combined", "combine-normalized", "combine-down",
                  "combine-silu", "combine-up", "combine-output", "mlp-output")
        if len(mix) != 6 * len(stages):
            raise ValueError("unexpected MLP family stage coverage")
        grouped = []
        pending = []
        for event in read_lines(current, "layer2-moe" + stem):
            pending.append(event)
            if event["stage"] == "final-output":
                grouped.append(pending)
                pending = []
        if pending or len(grouped) != 6:
            raise ValueError("incomplete layer-two MoE trace receipts")
        stock_mix = read_lines(frozen, "mlp-family-layer2" + stem) if intervened else mix
        if intervened:
            receipt = json.loads((current / "observations" / f"hc-up-layer2-mlp-plan-rank-{rank}.json").read_text())
            plans = {p["rows"]: p for p in receipt["full_intervention_plan"]}
            events = read_lines(current, "hc-up-layer2-mlp-intervention" + stem)
            sizes = tuple(mix[offset]["rows"] for offset in range(0, len(mix), len(stages)))
            if (receipt["rank"] != rank or set(plans) != {2164, 2292}
                    or len({p["expected_gate_sha256"] for p in plans.values()}) != 1
                    or sizes[:3] != (2164,) * 3 or sizes[4:] != (2292, 2292)
                    or tuple(e["rows"] for e in events) != tuple(size for size in sizes if size != 2168)):
                raise ValueError("incomplete layer-two MLP certified readbacks")
            for event in events:
                plan = plans[event["rows"]]
                if event != {"rank": rank, "rows": plan["rows"], "start": plan["start"],
                             "updated_words": len(plan["updates"]),
                             "stock_gate_sha256": plan["gate_sha256"],
                             "canonical_gate_sha256": plan["expected_gate_sha256"]}:
                    raise ValueError("layer-two MLP readback differs from sealed plan")
        observations = []
        for sample in matched:
            offset = sample * 280
            frozen_decoder = prior[offset:offset + 280]
            trial_decoder = decoder[offset:offset + 280]
            cutoff = next(i for i, row in enumerate(frozen_decoder)
                          if (row["layer"], row["stage"]) == (2, "mlp-input"))
            if (frozen_decoder[:cutoff] != trial_decoder[:cutoff]
                    or (not intervened and frozen_decoder != trial_decoder)):
                raise ValueError("layer-two MLP tracing changed frozen decoder fingerprints")
            at = sample * len(stages)
            arm = mix[at:at + len(stages)]
            rows = 2164 if sample < 3 else 2292
            if (tuple(r["stage"] for r in arm) != stages
                    or any((r["rank"], r["rows"], r["layer"]) != (rank, rows, 2) for r in arm)):
                raise ValueError("invalid layer-two MLP family stage sequence")
            if stock_mix[at:at + 6] != arm[:6]:
                raise ValueError("layer-two MLP stock gate or its producers differ")
            branches = grouped[sample]
            if (any((r["rank"], r["rows"]) != (rank, rows) for r in branches)
                    or [r["stage"] for r in branches] != [r["stage"] for r in grouped[0]]):
                raise ValueError("invalid layer-two MoE branch observations")
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(mix[:len(stages)], arm, strict=True)}
            if changes["entry"]:
                raise ValueError("layer-two attention output lost exact parity")
            if intervened:
                changes.pop("combine-up")  # This pre-readback tap remains stock.
            branch_changes = {a["stage"]: compare_history(a, b, span=2164)
                              for a, b in zip(grouped[0], branches, strict=True)}
            if branch_changes["final-output"] != changes["mlp-output"]:
                raise ValueError("MoE final output disagrees with the decoder")
            observations.append({"sample": sample, "rows": rows, "changes": changes,
                                 "first_difference": next((k for k, v in changes.items() if v), None),
                                 "moe_changes": branch_changes,
                                 "moe_inputs_match": not changes["combine-output"]})
        ranks.append({"rank": rank, "observations": observations})
    wire = []
    if intervened:
        solo = json.loads((current / "solo" / "0.json").read_text())["focal"]
        for sample in (1, 2):
            left, right = [json.loads((path / "grouped" / f"{sample}.json").read_text())
                           for path in (frozen, current)]
            wire.append({"sample": sample, "peer": comparisons([(left["peer"], right["peer"])])[0],
                         "solo_vs_mixed": comparisons([(solo, right["focal"])])[0]})
    return {"scope": "layer-two MLP and MoE after exact GDN output", "intervened": intervened,
            "ranks": ranks, "wire": wire}


def assess_layer2_moe_joint(frozen, current):
    """Assess the combined correction with exact upstream MLP inputs."""
    from assess_grouped_wire import comparisons

    matched = (0, 1, 2, 4, 5)
    ranks = []
    for rank in (0, 1):
        stem = f"-rank-{rank}.jsonl"
        receipt = json.loads((current / "observations" / f"layer2-moe-projection-plan-rank-{rank}.json").read_text())
        sites = {item["site"]: item for item in receipt["sites"]}
        events = read_lines(current, "layer2-moe-projection-intervention" + stem)
        prior = read_lines(frozen, "mixed-boundary" + stem)
        decoder = read_lines(current, "mixed-boundary" + stem)
        mix = read_lines(current, "mlp-family-layer2" + stem)
        stock_mix = read_lines(frozen, "mlp-family-layer2" + stem)
        attention = read_lines(current, "attention-family-layer3" + stem)
        geometries = tuple(decoder[i]["rows"] for i in range(0, len(decoder), 280))
        expected = tuple(rows for rows in geometries if rows != 2168)
        if (receipt["rank"] != rank or set(sites) != {"router", "shared-down_proj"}
                or len(prior) != 1680 or len(decoder) != 1680 or len(mix) != 48 or len(stock_mix) != 48
                or len(attention) % 6 or not attention or geometries[:3] != (2164,) * 3
                or geometries[3] not in (2164, 2168, 2292) or geometries[4:] != (2292, 2292)
                or len(events) != len(sites) * len(expected)):
            raise ValueError("unexpected layer-two MoE cohort or correction scope")
        for name, site in sites.items():
            plans = {plan["rows"]: plan for plan in site["full_intervention_plan"]}
            observed = [event for event in events if event["stage"] == name]
            if (set(plans) != {2164, 2292} or tuple(e["rows"] for e in observed) != expected
                    or len({p["expected_gate_sha256"] for p in plans.values()}) != 1):
                raise ValueError("layer-two MoE plan or readback geometry differs")
            for event in observed:
                plan = plans[event["rows"]]
                if event != {"rank": rank, "rows": plan["rows"], "start": plan["start"], "stage": name,
                             "updated_words": len(plan["updates"]), "weight_sha256": site["weight_sha256"],
                             "stock_output_sha256": plan["gate_sha256"],
                             "canonical_output_sha256": plan["expected_gate_sha256"]}:
                    raise ValueError("layer-two MoE readback differs from sealed projection")
        width = len(attention) // 6
        observations = []
        for sample in matched:
            offset = sample * 280
            cutoff = next(i for i, event in enumerate(decoder[offset:offset + 280])
                          if (event["layer"], event["stage"]) == (2, "mlp-output"))
            if prior[offset:offset + cutoff] != decoder[offset:offset + cutoff]:
                raise ValueError("layer-two MoE changed its upstream decoder")
            at = sample * 8
            if mix[at:at + 7] != stock_mix[at:at + 7] or compare_history(mix[6], mix[at + 6], span=2164):
                raise ValueError("layer-two MoE input lost exact parity")
            attn = attention[sample * width:(sample + 1) * width]
            changes = {a["stage"]: compare_history(a, b, span=2164)
                       for a, b in zip(attention[:width], attn, strict=True)}
            observations.append({"sample": sample, "rows": geometries[sample],
                                 "mlp_output_changes": compare_history(mix[7], mix[at + 7], span=2164),
                                 "layer3_changes": changes})
        ranks.append({"rank": rank, "observations": observations})
    solo = json.loads((current / "solo" / "0.json").read_text())["focal"]
    wire = []
    for sample in (1, 2):
        left, right = [json.loads((path / "grouped" / f"{sample}.json").read_text())
                       for path in (frozen, current)]
        wire.append({"sample": sample, "peer": comparisons([(left["peer"], right["peer"])])[0],
                     "solo_vs_mixed": comparisons([(solo, right["focal"])])[0]})
    return {"scope": "sealed layer-two MoE router and shared down, matched M2164/M2292",
            "ranks": ranks, "wire": wire}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--matched-m2292", action="store_true")
    mode.add_argument("--ple-bridge", action="store_true")
    mode.add_argument("--layer0-producers", action="store_true")
    mode.add_argument("--layer0-mlp-mix", action="store_true")
    mode.add_argument("--joint-layer0", action="store_true")
    mode.add_argument("--moe-branches", action="store_true")
    mode.add_argument("--layer1-moe-branches", action="store_true")
    mode.add_argument("--layer1-moe-joint", action="store_true")
    mode.add_argument("--attention-family", action="store_true")
    mode.add_argument("--layer2-attention-joint", action="store_true")
    mode.add_argument("--layer2-gdn-family", action="store_true")
    mode.add_argument("--layer2-qkvz-joint", action="store_true")
    mode.add_argument("--layer2-mlp-family", action="store_true")
    mode.add_argument("--layer2-mlp-joint", action="store_true")
    mode.add_argument("--layer2-moe-joint", action="store_true")
    mode.add_argument("--moe-joint", action="store_true")
    mode.add_argument("--ple-operations", action="store_true")
    mode.add_argument("--ple-joint", action="store_true")
    mode.add_argument("--layer1-attention-mix", action="store_true")
    mode.add_argument("--layer1-hc-joint", action="store_true")
    mode.add_argument("--layer1-mlp-mix", action="store_true")
    mode.add_argument("--layer1-mlp-joint", action="store_true")
    parser.add_argument("--span", type=int, choices=(2049, 2164), default=2049)
    args = parser.parse_args()
    if args.layer2_moe_joint:
        print(json.dumps(assess_layer2_moe_joint(args.stock, args.candidate), indent=2))
        return
    if args.layer2_mlp_family or args.layer2_mlp_joint:
        print(json.dumps(assess_layer2_mlp_family(args.stock, args.candidate,
                                               intervened=args.layer2_mlp_joint), indent=2))
        return
    if args.layer2_gdn_family or args.layer2_qkvz_joint:
        print(json.dumps(assess_layer2_gdn_family(args.stock, args.candidate,
                                               intervened=args.layer2_qkvz_joint), indent=2))
        return
    if args.layer2_attention_joint:
        print(json.dumps(assess_layer2_attention_joint(args.stock, args.candidate), indent=2))
        return
    if args.attention_family:
        print(json.dumps(assess_attention_family(args.stock, args.candidate), indent=2))
        return
    if args.layer1_moe_joint:
        print(json.dumps(assess_layer1_moe_joint(args.stock, args.candidate), indent=2))
        return
    if args.layer1_mlp_joint:
        print(json.dumps(assess_layer1_mlp_joint(args.stock, args.candidate), indent=2))
        return
    if args.layer1_mlp_mix:
        print(json.dumps(assess_layer1_mlp_mix(args.stock, args.candidate), indent=2))
        return
    if args.layer1_hc_joint:
        print(json.dumps(assess_layer1_hc_joint(args.stock, args.candidate), indent=2))
        return
    if args.layer1_attention_mix:
        print(json.dumps(assess_layer1_attention_mix(args.stock, args.candidate), indent=2))
        return
    if args.ple_joint:
        print(json.dumps(assess_ple_joint(args.stock, args.candidate), indent=2))
        return
    if args.ple_operations:
        print(json.dumps(assess_ple_operations(args.stock, args.candidate), indent=2))
        return
    if args.moe_joint:
        print(json.dumps(assess_moe_joint(args.stock, args.candidate), indent=2))
        return
    if args.moe_branches or args.layer1_moe_branches:
        print(json.dumps(assess_moe_branches(args.stock, args.candidate, layer=int(args.layer1_moe_branches)), indent=2))
        return
    if args.joint_layer0:
        print(json.dumps(assess_joint_layer0(args.stock, args.candidate), indent=2))
        return
    if args.layer0_mlp_mix:
        print(json.dumps(assess_layer0_mlp_mix(args.stock, args.candidate), indent=2))
        return
    if args.layer0_producers:
        print(json.dumps(assess_layer0_producers(args.stock, args.candidate), indent=2))
        return
    if args.ple_bridge:
        print(json.dumps(assess_ple_bridge(args.stock, args.candidate), indent=2))
        return
    if args.matched_m2292:
        print(json.dumps(assess_matched_m2292(args.stock, args.candidate, span=args.span), indent=2))
        return
    ranks = [assess_rank(args.stock, args.candidate, rank, full=args.full, span=args.span) for rank in (0, 1)]
    print(json.dumps({"ranks": ranks,
                      "wire": assess_wire(args.stock, args.candidate, ranks, full=args.full)},
                     indent=2))


if __name__ == "__main__":
    main()

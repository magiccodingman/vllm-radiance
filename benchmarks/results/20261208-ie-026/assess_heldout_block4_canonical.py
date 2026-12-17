"""Grade the bounded canonical block-four QKV serving intervention."""

import argparse
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_token44_convolution import read_convolution, read_projection
from assess_heldout_token45_producer import assess as assess_producer, read_state
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


BLOCK_BOUNDARIES = (
    "exit.01.block", "layer2.input", "layer2.attention_input", "gdn.qkv", "gdn.z",
    "gdn.a", "gdn.b", "gdn.conv", "gdn.recurrent", "gdn.normalized", "gdn.out_local",
    "gdn.out_reduced", "layer2.attention_result", "exit.02.block", "layer3.input",
    "attn_hc3.norm", "attn_hc3.down_packed", "layer3.attention_input",
    "qsa.input", "qsa.raw-qkv", "qsa.effective-qkv", "qsa.main-query", "qsa.selected",
    "qsa.attention-result", "qsa.local-projection-input", "qsa.out_local", "qsa.out_replayed",
    "qsa.out_reduced", "layer3.attention_result", "mlp_hc3.norm", "mlp_hc3.down_packed",
    "mlp_hc3.up", "layer3.mlp_input", "layer3.mlp_result", "exit.03.block",
    "layer4.input", "layer4.attention_input", "gdn4.conv", "gdn4.recurrent", "exit.04.block",
    "exit.05.block", "exit.06.block", "exit.07.block", "exit.39.block",
)


def consumed_history(observer, step, slot):
    stem = observer / f"dictionary-gdn2-history-step-{step:03}"
    receipt = read(stem.with_suffix(".json"))
    span = 4096 * 6 * 2
    raw = private_bytes(stem.with_suffix(".raw"), span, size=span)
    full = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4096, 6)
    window = receipt["window"]
    history = full[:, window:window + 3]
    if ((receipt["step"], receipt["slot"]) != (step, slot) or not 0 <= window <= 3
            or sha(full) != receipt["full_sha256"] or sha(history) != receipt["history_sha256"]):
        raise ValueError("block-two consumed convolution history failed authentication")
    return history


def compare_boundaries(observer, rank, placements):
    solo_step, solo_slot, _ = placements[0]
    reference = {site: fingerprint(observer, rank, solo_step, solo_slot, site)
                 for site in BLOCK_BOUNDARIES}
    reports = []
    for step, slot, _ in placements:
        current = {site: fingerprint(observer, rank, step, slot, site) for site in BLOCK_BOUNDARIES}
        packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
        start, stop = packet["query_starts"][slot:slot + 2]
        positions = packet["positions"][start:stop]
        if len(positions) != 4:
            raise ValueError("boundary comparison requires four logical focal rows")
        changed = {site: [pos for pos, a, b in zip(positions, reference[site], current[site], strict=True)
                          if a != b] for site in BLOCK_BOUNDARIES}
        result = dict(first_changed_site=next((site for site, values in changed.items() if values), None),
                      changed_positions=changed)
        if rank == 0:
            a, b = (consumed_history(observer, *coords) for coords in ((solo_step, solo_slot), (step, slot)))
            result["block2_history_changed_coordinates"] = torch.nonzero(
                a.view(torch.int16) != b.view(torch.int16)).tolist()
        reports.append(result)
    return reports


def grade_block2_reference(observer, placements, checkpoint, results):
    from assess_heldout_qsa7 import capture
    from assess_verifier_successor_qsa3_reference import out_weight
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    plan = read(observer / "gdn2-split-reference.manifest")
    weight = out_weight(checkpoint, 1, layer=2, projection="linear_attn.out_proj")
    weight_hash = sha(weight)
    if weight_hash != plan["out"]["weight_sha256"]:
        raise ValueError("block-two projection weights no longer match the frozen split plan")
    solo_history = consumed_history(observer, *placements[0][:2])
    reference = None
    for (step, slot, rows), r0, r1 in zip(placements, results[0], results[1], strict=True):
        _, frame = capture(observer, 1, step, slot, rows, weight_hash, family="gdn2", kind="out")
        inputs = frame["input"]
        if [sha(row) for row in inputs] != fingerprint(observer, 1, step, slot, "gdn.normalized"):
            raise ValueError("block-two rank-one projection input differs from normalized output")
        if sha(inputs) != plan["out"]["input_sha256"]:
            raise ValueError("block-two rank-one projection input changed since the split plan")
        certified, _ = certify_tiled_fp64_bf16_projection(inputs, weight)
        certified_hash = sha(certified)
        if certified_hash != plan["out"]["exact_sha256"]:
            raise ValueError("block-two rank-one projection differs from the prior certified reference")
        if reference is None:
            reference = frame["stock"]
        r1["remaining_frontier"]["block2_output_reference"] = dict(
            certified_sha256=certified_hash,
            stock_changed_words_by_row=(frame["stock"].view(torch.int16)
                                        != certified.view(torch.int16)).sum(dim=1).tolist(),
            stock_changed_words_from_solo_by_row=(frame["stock"].view(torch.int16)
                                                  != reference.view(torch.int16)).sum(dim=1).tolist(),
        )
        history = consumed_history(observer, step, slot)
        fields = r0["remaining_frontier"]["block2_history_changed_coordinates"]
        old_mask = [[item["channel"], item["column"] - plan["window"]] for item in plan["history"]]
        r0["remaining_frontier"]["block2_prior_history_plan_matches"] = (
            rows == 8 and fields == old_mask and sha(history) == plan["history_stock_sha256"]
            and sha(solo_history) == plan["history_solo_sha256"]
        )


def verify_split_application(observer, placements):
    plan = read(observer / "gdn2-split-reference.manifest")
    for step, slot, rows in placements:
        history = observer / f"dictionary-gdn2-history-apply-step-{step:03}.json"
        if rows == 8:
            receipt = read(history)
            if receipt != dict(step=step, slot=slot, stock_shadow_exact=True, peer_exact=True,
                               history_words=len(plan["history"]),
                               effective=fingerprint(observer, 0, step, slot, "gdn.conv")):
                raise ValueError("combined split did not apply the authenticated convolution history")
        elif history.exists():
            raise ValueError("combined split changed the solo convolution")
        out = read(observer / f"dictionary-gdn2-out-apply-step-{step:03}.json")
        if out != dict(step=step, slot=slot, rows=rows, peers_exact=True,
                       exact_sha256=plan["out"]["exact_sha256"]):
            raise ValueError("combined split did not apply the authenticated output reference")


def grade_qsa_output_reference(observer, placements, checkpoint, ranks):
    from assess_heldout_qsa7 import capture
    from assess_verifier_successor_qsa3_reference import out_weight
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    plan = read(observer / "qsa3-out-reference.manifest")
    for rank in (0, 1):
        weight = out_weight(checkpoint, rank, layer=3)
        weight_hash = sha(weight)
        reference = None
        for (step, slot, rows), case in zip(placements, ranks[rank], strict=True):
            _, frame = capture(observer, rank, step, slot, rows, weight_hash, family="block3", kind="out")
            inputs, stock = frame["input"], frame["stock"]
            if [sha(row) for row in inputs] != fingerprint(
                    observer, rank, step, slot, "qsa.local-projection-input"):
                raise ValueError("retained QSA projection frame differs from native projection inputs")
            if reference is None:
                reference, _ = certify_tiled_fp64_bf16_projection(inputs, weight)
                input_hash = sha(inputs)
            if sha(inputs) != input_hash:
                raise ValueError("QSA output reference requires the same inputs in every placement")
            errors = (stock.view(torch.int16) != reference.view(torch.int16)).sum(1).tolist()
            case["qsa_output_reference"] = dict(
                input_sha256=input_hash, stock_sha256=sha(stock), weight_sha256=weight_hash,
                canonical_sha256=sha(reference), stock_changed_words_by_row=errors,
                saved_plan_exact=(rank == 1 and weight_hash == plan["weight_sha256"]
                                  and input_hash == plan["input_sha256"]
                                  and sha(reference) == plan["exact_sha256"]
                                  and (sha(stock) == plan["stock_sha256"] if rows == 8 else not any(errors))),
            )


def verify_qsa_output_application(observer, placements):
    plan = read(observer / "qsa3-out-reference.manifest")
    span = 4 * 2048 * 2
    raw = private_bytes(observer / "qsa3-out-rank1.raw", span, size=span)
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 2048)
    if sha(reference) != plan["exact_sha256"]:
        raise ValueError("QSA reference content does not match its manifest")
    for step, slot, rows in placements:
        path = observer / f"dictionary-qsa3-out-apply-step-{step:03}.json"
        if rows == 8:
            if read(path) != dict(step=step, slot=slot, mask=plan["mask"], peers_exact=True,
                                  exact_sha256=plan["exact_sha256"]):
                raise ValueError("QSA repair receipt did not match the expected placement and reference")
        elif path.exists():
            raise ValueError("QSA output intervention reached the solo control")
        if fingerprint(observer, 1, step, slot, "qsa.out_replayed") != [sha(row) for row in reference]:
            raise ValueError("effective rank-one QSA output does not match the certified reference")


BLOCK5_BOUNDARIES = (
    "layer5.input", "attn_hc5.norm", "attn_hc5.down_packed", "layer5.attention_input",
    "gdn5.qkv", "gdn5.a", "gdn5.b", "gdn5.conv", "gdn5.recurrent", "gdn5.z",
    "gdn5.normalized", "gdn5.out_local", "gdn5.out_reduced", "layer5.attention_result",
    "mlp_hc5.norm", "mlp_hc5.down_packed", "layer5.mlp_input", "layer5.mlp_result", "exit.05.block",
    "layer6.input", "layer6.attention_input", "gdn6.qkv", "gdn6.conv", "gdn6.recurrent",
    "gdn6.normalized", "gdn6.out_local", "gdn6.out_reduced", "exit.06.block",
)


def grade_gdn_frontier(observer, placements, checkpoint, ranks, plan_dir=None, applied=False,
                       state_control=None, *, layer=5, output_plan=None, output_applied=False,
                       projection_kinds=("qkvz", "out")):
    if (not projection_kinds or not set(projection_kinds) <= {"qkvz", "out"}
            or ((applied or plan_dir is not None) and "qkvz" not in projection_kinds)
            or ((output_applied or output_plan is not None) and "out" not in projection_kinds)):
        raise ValueError("requested projection references do not cover the requested intervention")
    sites = BLOCK5_BOUNDARIES
    if layer == 6:
        sites = tuple(site.replace("5.", "6.") for site in BLOCK5_BOUNDARIES if "_hc5." not in site)
    family = f"block{layer}"
    from assess_heldout_qsa7 import capture
    from assess_verifier_successor_qsa3_reference import out_weight
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
    from replay_qkvz_family import checkpoint_weight

    state_placements = None
    if state_control is not None:
        state_observer = state_control / "panel-1/observer"
        state_placements, _ = assessed_placements(state_observer)
    if applied and state_placements is None:
        raise ValueError(f"{family} canonical application requires its independent state control")
    for rank in (0, 1):
        weights = dict(qkvz=checkpoint_weight(checkpoint, rank, layer),
                       out=out_weight(checkpoint, rank, layer=layer, projection="linear_attn.out_proj"))
        weights = {kind: weight for kind, weight in weights.items() if kind in projection_kinds}
        checks = {kind: sha(weight) for kind, weight in weights.items()}
        solo_step, solo_slot, _ = placements[0]
        solo = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in sites}
        solo_state, solo_frames, canonical_arms = None, {}, []
        canonical = None
        out_canonical, out_arms = None, []
        for index, ((step, slot, rows), case) in enumerate(zip(placements, ranks[rank], strict=True)):
            state = read(observer / f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json")
            if (state["rank"], state["step"], state["slot"]) != (rank, step, slot):
                raise ValueError(f"{family} reader receipt does not match the sealed placement")
            unchanged_state = None
            if state_placements is not None:
                before_step, before_slot, before_rows = state_placements[index]
                before = read(state_observer / f"dictionary-gdn{layer}-state-rank-{rank}-step-{before_step:03}.json")
                fields = ("accepted", "history_sha256", "recurrent_sha256")
                if ((before_slot, before_rows) != (slot, rows)
                        or any(before[field] != state[field] for field in fields)):
                    raise ValueError("projection-only intervention changed the authenticated incoming state")
                unchanged_state = True
            if solo_state is None:
                solo_state = state
            differences = {}
            for site in sites:
                live = fingerprint(observer, rank, step, slot, site)
                differences[site] = [46 + i for i, (a, b) in enumerate(zip(solo[site], live, strict=True)) if a != b]
            projections = {}
            for kind, weight in weights.items():
                _, frame = capture(observer, rank, step, slot, rows, checks[kind], family=family, kind=kind)
                inputs, stock = frame["input"], frame["stock"]
                if kind not in solo_frames:
                    solo_frames[kind] = frame
                base = solo_frames[kind]
                exact, _ = certify_tiled_fp64_bf16_projection(inputs, weight)
                if kind == "qkvz":
                    tested = exact if applied else stock
                    for site, part in ((f"gdn{layer}.qkv", tested[:, :4096]), (f"gdn{layer}.z", tested[:, 4096:])):
                        if [sha(row) for row in part] != fingerprint(observer, rank, step, slot, site):
                            raise ValueError(f"{family} packed projection differs from its native split")
                    if canonical is None:
                        canonical = exact
                    if sha(exact) != sha(canonical) or sha(inputs) != sha(base["input"]):
                        raise ValueError(f"{family} canonical matrix requires identical activation inputs")
                    canonical_arms.append(dict(slot=slot, rows=rows, stock_sha256=sha(stock)))
                    if applied:
                        receipt = read(observer / f"dictionary-gdn{layer}-qkvz-apply-rank-{rank}-step-{step:03}.json")
                        if receipt != dict(rank=rank, step=step, slot=slot, rows=rows,
                                           canonical_sha256=sha(exact), stock_sha256=sha(stock), peers_exact=True):
                            raise ValueError(f"{family} canonical application differs from the reference")
                if kind == "out" and (output_plan is not None or output_applied):
                    if out_canonical is None:
                        out_canonical = exact
                    if sha(inputs) != sha(base["input"]) or sha(exact) != sha(out_canonical):
                        raise ValueError(f"{family} output reference requires matched input and certified output")
                    out_arms.append(dict(slot=slot, rows=rows, stock_sha256=sha(stock)))
                    if output_applied:
                        receipt = read(observer / f"dictionary-gdn{layer}-out-apply-rank-{rank}-step-{step:03}.json")
                        if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                           canonical_sha256=sha(exact), stock_sha256=sha(stock)):
                            raise ValueError(f"{family} output application did not match the certified arm")
                projections[kind] = dict(
                    input_sha256=sha(inputs), stock_sha256=sha(stock), canonical_sha256=sha(exact),
                    weight_sha256=checks[kind],
                    input_changed_words=(inputs.view(torch.int16) != base["input"].view(torch.int16)).sum(1).tolist(),
                    stock_changed_words=(stock.view(torch.int16) != base["stock"].view(torch.int16)).sum(1).tolist(),
                    stock_words_from_canonical=(stock.view(torch.int16) != exact.view(torch.int16)).sum(1).tolist(),
                )
            case[f"{family}_frontier"] = dict(
                first_changed_site=next((site for site, values in differences.items() if values), None),
                changed_positions=differences, projections=projections,
                history_exact=state["history_sha256"] == solo_state["history_sha256"],
                recurrent_read_exact=state["recurrent_sha256"] == solo_state["recurrent_sha256"],
                accepted_count_exact=state["accepted"] == solo_state["accepted"],
                incoming_state_unchanged_from_control=unchanged_state,
            )

        if plan_dir is not None:
            manifest = dict(rank=rank, positions=[46, 47, 48, 49], canonical_sha256=sha(canonical),
                            input_sha256=sha(solo_frames["qkvz"]["input"]),
                            weight_sha256=checks["qkvz"], arms=canonical_arms)
            for suffix, payload in (("manifest", json.dumps(manifest, sort_keys=True).encode()),
                                    ("raw", canonical.contiguous().view(torch.uint8).numpy().tobytes())):
                path = plan_dir / f"{family}-qkvz-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(payload)

        if output_plan is not None:
            manifest = dict(rank=rank, positions=[46, 47, 48, 49], canonical_sha256=sha(out_canonical),
                            input_sha256=sha(solo_frames["out"]["input"]),
                            weight_sha256=checks["out"], arms=out_arms)
            for suffix, payload in (("manifest", json.dumps(manifest, sort_keys=True).encode()),
                                    ("raw", out_canonical.contiguous().view(torch.uint8).numpy().tobytes())):
                path = output_plan / f"{family}-out-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(payload)


def grade_block6_factorial(observer, placements, control, ranks, combined):
    baseline = control / "panel-1/observer"
    old_placements, _ = assessed_placements(baseline)
    solo_step, solo_slot, _ = placements[0]
    for rank in (0, 1):
        solo_conv = fingerprint(observer, rank, solo_step, solo_slot, "gdn6.conv")
        state = read(observer / f"dictionary-gdn6-state-rank-{rank}-step-{solo_step:03}.json")
        for (step, slot, rows), (previous, _, _), case in zip(
                placements, old_placements, ranks[rank], strict=True):
            current_logits = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            frozen_logits = read(baseline / f"target-verifier-rank-{rank}-step-{previous:03}.json")
            if not combined and current_logits["hashes"]["target_logits"] != frozen_logits["hashes"]["target_logits"]:
                raise ValueError("block-six state diagnostic changed the frozen live raw logits")
            path = observer / f"dictionary-gdn6-factorial-rank-{rank}-step-{step:03}.json"
            if rows == 4:
                if path.exists():
                    raise ValueError("block-six state substitution touched a solo arm")
                continue
            receipt = read(path)
            if ((receipt["rank"], receipt["step"], receipt["slot"]) != (rank, step, slot)
                    or not receipt["stock_exact"] or not receipt["peers_exact"]
                    or receipt["solo_history_sha256"] != state["history_sha256"]
                    or receipt["solo_recurrent_input_sha256"] != state["recurrent_sha256"]
                    or set(receipt["variants"]) != {"stock", "history", "recurrent", "both"}):
                raise ValueError("block-six factorial replay failed provenance or stock and peer controls")
            applied_path = observer / f"dictionary-gdn6-combined-rank-{rank}-step-{step:03}.json"
            if combined:
                expected = dict(rank=rank, step=step, slot=slot, peer_exact=True, native_writes_preserved=True,
                                output=receipt["variants"]["both"]["output"])
                if read(applied_path) != expected:
                    raise ValueError("guarded block-six correction did not preserve peers and native writes")
                if fingerprint(observer, rank, step, slot, "gdn6.recurrent") != fingerprint(
                        observer, rank, solo_step, solo_slot, "gdn6.recurrent"):
                    raise ValueError("guarded block-six correction did not reach the effective recurrent output")
            elif applied_path.exists():
                raise ValueError("shadow-only factorial produced an application receipt")
            case["block6_factorial"] = dict(
                stock_exact=True,
                peers_exact=True,
                history_only_conv_changed_positions=[46 + i for i, (a, b) in enumerate(
                    zip(receipt["history_output"], solo_conv, strict=True)) if a != b],
                changed_positions_from_solo={
                    name: {kind: [46 + i for i, (a, b) in enumerate(
                        zip(values, receipt["solo"][kind], strict=True)) if a != b]
                           for kind, values in arms.items()}
                    for name, arms in receipt["variants"].items()
                },
            )


def grade_block6_producers(observer, ranks, *, require_projection=False):
    for rank, cases in ranks.items():
        reference, projection_reference = None, None
        for case in cases:
            writer, consumer, slot = (case[k] for k in ("writer_step", "step", "slot"))
            producer = read(observer / f"packet-rank-{rank}-step-{writer:03}.json")
            reader = read(observer / f"packet-rank-{rank}-step-{consumer:03}.json")
            owner_slot = producer["owners"].index(reader["owners"][slot])
            p_start, p_stop = producer["query_starts"][owner_slot:owner_slot + 2]
            c_start = reader["query_starts"][slot]
            state = read(observer / f"dictionary-gdn6-state-rank-{rank}-step-{consumer:03}.json")
            recurrence = read(observer / f"dictionary-gdn6-writer-rank-{rank}-step-{writer:03}.json")
            conv = read(observer / f"dictionary-gdn6-conv-writer-rank-{rank}-step-{writer:03}.json")
            if (producer["positions"][p_start:p_stop] != [44, 45, 46, 47]
                    or reader["positions"][c_start] != 46 or not 1 <= state["accepted"] <= 2
                    or any((item["rank"], item["step"], item["slot"]) != (rank, writer, owner_slot)
                           for item in (recurrence, conv))):
                raise ValueError("block-six producer ownership or accepted position differs")
            offset = state["accepted"] - 1
            if reference is None:
                reference = recurrence, conv
            r0, c0 = reference
            projection = None
            if require_projection:
                item = read(observer / f"dictionary-gdn6-producer-qkvz-rank-{rank}-step-{writer:03}.json")
                if ((item["rank"], item["step"], item["slot"]) != (rank, writer, owner_slot)
                        or item["qkv"] != conv["packed"]):
                    raise ValueError("block-six producer projection does not bind to the native convolution")
                if projection_reference is None:
                    projection_reference = item
                if any(item[k] != projection_reference[k] for k in ("storage", "stride")):
                    raise ValueError("block-six producer weight storage changed across placements")
                projection = dict(
                    weight_storage_and_stride_exact=True,
                    input_changed_positions=[44 + i for i, (a,b) in enumerate(zip(
                        item["inputs"], projection_reference["inputs"], strict=True)) if a != b],
                    z_changed_positions=[44 + i for i, (a,b) in enumerate(zip(
                        item["z"], projection_reference["z"], strict=True)) if a != b],
                )
            case["block6_state_producer"] = dict(
                positions=[44, 45], accepted_position=44 + offset, projection=projection,
                convolution_write_matches_read=conv["windows"][offset] == state["history_sha256"],
                recurrent_write_matches_read=recurrence["written"][offset]["full"] == state["recurrent_sha256"],
                incoming_convolution_exact=conv["consumed_history_sha256"] == c0["consumed_history_sha256"],
                incoming_recurrent_exact=recurrence["incoming"]["full"] == r0["incoming"]["full"],
                packed_different_positions=[44+i for i,(a,b) in enumerate(zip(conv["packed"], c0["packed"], strict=True)) if a!=b],
                convolution_different_positions=[44+i for i,(a,b) in enumerate(zip(conv["output"], c0["output"], strict=True)) if a!=b],
                recurrent_operands_different_positions={name: [44+i for i,(a,b) in enumerate(
                    zip(values, r0["operands"][name], strict=True)) if a!=b] for name, values in recurrence["operands"].items()},
            )


def grade_block6_mlp(observer, placements, checkpoint, ranks, control, plan_dir, applied):
    from assess_heldout_qsa7 import capture
    from assess_verifier_successor_shared3_reference import checkpoint_weight
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    frozen = control / "panel-1/observer"
    old_placements, _ = assessed_placements(frozen)
    sites = ("layer6.attention_result", "mlp_hc6.norm", "mlp_hc6.down_packed", "mlp_hc6.up",
             "layer6.mlp_input", "mlp6.router_input", "mlp6.router_logits", "mlp6.topk_ids",
             "mlp6.topk_weights", "mlp6.routed_before_combine", "mlp6.gate-up.input",
             "mlp6.gate-up.output", "mlp6.down.input", "mlp6.down.output",
             "mlp6.gate.input", "mlp6.gate.output", "mlp6.shared_before_combine",
             "layer6.mlp_result", "exit.06.block")
    for rank in (0, 1):
        solo_step, solo_slot, _ = placements[0]
        optional = {"mlp6.topk_ids", "mlp6.topk_weights"}
        available = tuple(site for site in sites if site not in optional or (
            observer / f"heldout-{site}-rank-{rank}-step-{solo_step:03}.json").is_file())
        missing = sorted(optional - set(available))
        baseline = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in available}
        weights = {kind: checkpoint_weight(checkpoint, rank, kind, layer=6)
                   for kind in ("gate-up", "down", "gate")}
        solo_projection = {}
        gate_up_arms, gate_up_reference = [], None
        for layout, old, case in zip(placements, old_placements, ranks[rank], strict=True):
            step, slot, _ = layout
            logits = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            prior = read(frozen / f"target-verifier-rank-{rank}-step-{old[0]:03}.json")
            frozen_exact = logits["hashes"]["target_logits"] == prior["hashes"]["target_logits"]
            if not applied and not frozen_exact:
                raise ValueError("block-six MLP observer changed frozen raw logits")
            if any((observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file()
                   for site in missing):
                raise ValueError("block-six router trace availability differs between placements")
            positions = {site: [46 + i for i, (a, b) in enumerate(zip(
                baseline[site], fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site in available}
            projections = {}
            for kind, weight in weights.items():
                _, frame = capture(observer, rank, *layout, sha(weight), family="mlp6", kind=kind)
                actual, stock = frame["input"], frame["stock"]
                if kind not in solo_projection:
                    solo_projection[kind] = frame
                exact, _ = certify_tiled_fp64_bf16_projection(actual, weight)
                original = solo_projection[kind]
                if kind == "gate-up" and rank == 1:
                    if gate_up_reference is None:
                        gate_up_reference = exact
                    if sha(exact) != sha(gate_up_reference):
                        raise ValueError("block-six shared gate/up does not share one canonical reference")
                    gate_up_arms.append(dict(slot=slot, rows=layout[2], stock_sha256=sha(stock)))
                    if applied:
                        receipt = read(observer / f"dictionary-gdn6-gate-up-apply-rank-1-step-{step:03}.json")
                        if receipt != dict(step=step, rank=1, slot=slot, rows=layout[2], peers_exact=True,
                                           canonical_sha256=sha(exact), stock_sha256=sha(stock)):
                            raise ValueError("block-six gate/up application failed role or peer verification")
                        if fingerprint(observer, rank, step, slot, "mlp6.gate-up.effective") != [
                                sha(row) for row in exact]:
                            raise ValueError("block-six gate/up effective rows differ from the reference")
                projections[kind] = dict(
                    weight_sha256=sha(weight), input_sha256=sha(actual),
                    stock_sha256=sha(stock), canonical_sha256=sha(exact),
                    input_words_changed=(actual.view(torch.int16) != original["input"].view(torch.int16)).sum(1).tolist(),
                    stock_words_changed=(stock.view(torch.int16) != original["stock"].view(torch.int16)).sum(1).tolist(),
                    stock_words_from_canonical=(stock.view(torch.int16) != exact.view(torch.int16)).sum(1).tolist(),
                )
            case["block6_mlp"] = dict(changed_positions=positions, projections=projections,
                                     unobserved_router_stages=missing, frozen_logits_exact=frozen_exact)

        if plan_dir is not None and rank == 1:
            manifest = dict(rank=rank, positions=[46, 47, 48, 49], canonical_sha256=sha(gate_up_reference),
                            input_sha256=sha(solo_projection["gate-up"]["input"]),
                            weight_sha256=sha(weights["gate-up"]), arms=gate_up_arms)
            for suffix, data in (("manifest", json.dumps(manifest, sort_keys=True).encode()),
                                 ("raw", gate_up_reference.contiguous().view(torch.uint8).numpy().tobytes())):
                path = plan_dir / f"mlp6-gate-up-rank1.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(data)


BLOCK7_FRONTIER = ("layer7.input", "layer7.attention_input", "qsa7.input", "qsa7.raw-qkv",
                   "qsa7.attention-result", "qsa7.projection-output", "layer7.attention_result",
                   "layer7.mlp_input", "exit.07.block")


def grade_block7_boundaries(observer, placements, ranks):
    for rank, cases in ranks.items():
        step, slot, _ = placements[0]
        available = tuple(site for site in BLOCK7_FRONTIER if (
            observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file())
        missing = [site for site in BLOCK7_FRONTIER if site not in available]
        if not {"layer7.input", "layer7.attention_input", "exit.07.block"} <= set(available):
            raise ValueError("missing required block-seven boundary")
        solo = {site: fingerprint(observer, rank, step, slot, site) for site in available}
        exits = [fingerprint(observer, rank, step, slot, f"exit.{layer:02d}.block") for layer in range(40)]
        for (step, slot, _), case in zip(placements, cases, strict=True):
            first_exit = next((layer for layer, expected in enumerate(exits) if fingerprint(
                observer, rank, step, slot, f"exit.{layer:02d}.block") != expected), None)
            changes = {site: [46 + i for i, (a,b) in enumerate(zip(
                reference, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site, reference in solo.items()}
            case["block7_frontier"] = dict(
                changed_positions=changes, unobserved_sites=missing, first_different_block_exit=first_exit,
                first_changed_site=next((site for site, values in changes.items() if values), None),
            )


def grade_block7_qsa(observer, placements, checkpoint, ranks, control, plan_dir=None, factorial=False,
                     applied=False, *, projection_plan=None, projection_applied=False,
                     output_plan=None, output_projection_applied=False):
    from assess_heldout_dictionary_block3_cache import attention, read_cache
    from assess_verifier_successor_qsa3_reference import out_weight
    from assess_heldout_qsa7 import capture
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
    from replay_qsa3_qkv import checkpoint_qkv

    frozen = control / "panel-1/observer"
    old_placements, _ = assessed_placements(frozen)
    cuts = {"q": slice(0, 4096), "k": slice(4096, 4352), "v": slice(4352, 4608)}
    for rank, cases in ranks.items():
        weight = checkpoint_qkv(checkpoint, rank, layer=7)
        weight_hash = sha(weight)
        solo_capture, solo_cache, exact = None, None, None
        arms, projection_arms = [], []
        writer_log = read(observer / f"dictionary-qsa7-writers-rank-{rank}.json") if factorial else None
        solo_writer_input, solo_out, output_reference = None, None, None
        output_arms = []
        output_weight = out_weight(checkpoint, rank, layer=7) if applied or projection_applied else None
        for layout, old, case in zip(placements, old_placements, cases, strict=True):
            step, slot, _ = layout
            logits = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            previous = read(frozen / f"target-verifier-rank-{rank}-step-{old[0]:03}.json")
            if not (applied or projection_applied) and logits["hashes"]["target_logits"] != previous["hashes"]["target_logits"]:
                raise ValueError("QSA7 capture changed the frozen raw verifier outputs")
            _, frame = capture(observer, rank, *layout, weight_hash, family="qsa7", kind="qkv")
            cache_meta, dtype, cache_frames = read_cache(observer, rank, *layout, layer=7, shadow=applied)
            if solo_capture is None:
                solo_capture, solo_cache = frame, (cache_meta, dtype, cache_frames)
                exact, _ = certify_tiled_fp64_bf16_projection(frame["input"], weight)
            if sha(frame["input"]) != sha(solo_capture["input"]) or dtype != solo_cache[1]:
                raise ValueError("QSA7 projection inputs or FP8 format changed across placements")
            projection_arms.append(dict(slot=slot, rows=layout[2], stock_sha256=sha(frame["stock"][:, :4096])))
            if projection_applied:
                path = observer / f"dictionary-gdn7-q-apply-rank-{rank}-step-{step:03}.json"
                if read(path) != dict(rank=rank, step=step, slot=slot, rows=layout[2], peers_exact=True,
                                      canonical_sha256=sha(exact[:, :4096]), stock_sha256=sha(frame["stock"][:, :4096])):
                    raise ValueError("QSA7 query projection did not apply the sealed reference")
                effective = torch.cat((exact[:, :4096], frame["stock"][:, 4096:]), dim=1)
                if fingerprint(observer, rank, step, slot, "qsa7.effective-qkv") != [sha(row) for row in effective]:
                    raise ValueError("QSA7 query correction did not preserve stock K/V")
            stock = frame["stock"].view(torch.int16)
            comparisons = {
                name: dict(stock_words_from_solo=(stock[:, span] != solo_capture["stock"].view(
                    torch.int16)[:, span]).sum(1).tolist(),
                           stock_words_from_canonical=(stock[:, span] != exact.view(
                               torch.int16)[:, span]).sum(1).tolist())
                for name, span in cuts.items()
            }
            cache = []
            for previous_row, row, a, b in zip(solo_cache[0]["selected"], cache_meta["selected"],
                                               solo_cache[2], cache_frames, strict=True):
                left = {token: i for i, token in enumerate(previous_row["logical"])}
                right = {token: i for i, token in enumerate(row["logical"])}
                common = sorted(left.keys() & right.keys())
                key_tokens_changed = [token for token in common if sha(a["key"][left[token]]) != sha(b["key"][right[token]])]
                value_tokens_changed = [token for token in common if sha(a["value"][left[token]]) != sha(b["value"][right[token]])]
                solo_attention = sha(attention(a, dtype))
                contrasts = None
                if previous_row["logical"] == row["logical"] and 45 in right:
                    cache_only = dict(b, key=b["key"].clone(), value=b["value"].clone())
                    cache_only["key"][right[45]].copy_(a["key"][left[45]])
                    cache_only["value"][right[45]].copy_(a["value"][left[45]])
                    contrasts = dict(
                        query_only_exact=sha(attention(dict(b, query=a["query"]), dtype)) == solo_attention,
                        token45_cache_only_exact=sha(attention(cache_only, dtype)) == solo_attention,
                        both_exact=sha(attention(dict(cache_only, query=a["query"]), dtype)) == solo_attention,
                    )
                cache.append(dict(
                    position=row["position"], order_exact=previous_row["logical"] == row["logical"],
                    membership_exact=left.keys() == right.keys(), query_exact=sha(a["query"]) == sha(b["query"]),
                    key_tokens_changed=key_tokens_changed, value_tokens_changed=value_tokens_changed,
                    native_attention_exact=sha(a["stock"]) == sha(b["stock"]),
                    fp64_attention_exact=solo_attention == sha(attention(b, dtype)),
                    fp64_contrasts=contrasts,
                ))
            arms.append(dict(slot=slot, rows=layout[2], captures=[
                {key: row[key] for key in ("position", "logical", "hashes")} for row in cache_meta["selected"]
            ]))
            case["block7_qsa"] = dict(weight_sha256=weight_hash, input_sha256=sha(frame["input"]),
                                       canonical_qkv_sha256=sha(exact), projection=comparisons, cache=cache)

            if factorial:
                slot = layout[1]
                consumer = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
                owner = consumer["owners"][slot]
                found = []
                for item in writer_log:
                    if item["rank"] != rank or item["step"] >= step:
                        continue
                    prior = read(observer / f"packet-rank-{rank}-step-{item['step']:03}.json")
                    for writer in item["writers"]:
                        if writer["logical"] == 45 and prior["owners"][writer["owner"]] == owner:
                            found.append((item["step"], writer))
                if not found:
                    raise ValueError("QSA7 token-45 read has no preceding owner write")
                writer_step, writer = max(found, key=lambda item: item[0])
                producer = read(observer / f"dictionary-qsa7-producer-rank-{rank}-step-{writer_step:03}.json")
                if (producer["rank"], producer["step"], producer["slot"]) != (rank, writer_step, writer["owner"]):
                    raise ValueError("QSA7 packed producer receipt lost its owner")
                if producer["packed"][1] != writer["qkv_sha256"]:
                    raise ValueError("QSA7 raw producer does not match its native cache writer input")
                for row, frame in zip(cache_meta["selected"], cache_frames, strict=True):
                    index = row["logical"].index(45)
                    if (row["physical_pages"][index] != writer["physical_page"]
                            or sha(frame["key"][index]) != writer["key_sha256"]
                            or sha(frame["value"][index]) != writer["value_sha256"]):
                        raise ValueError("QSA7 token-45 cache read did not bind the last native owner write")
                if solo_writer_input is None:
                    solo_writer_input = producer
                case["block7_qsa"]["writer"] = dict(
                    writer_step=writer_step, owner_slot=writer["owner"], position=45,
                    native_bytes_match_selected_read=True,
                    projection_input_exact_by_token=[a == b for a,b in zip(
                        producer["inputs"], solo_writer_input["inputs"], strict=True)],
                    packed_qkv_exact_by_token=[a == b for a,b in zip(
                        producer["packed"], solo_writer_input["packed"], strict=True)],
                )
                path = observer / f"dictionary-qsa7-factorial-rank-{rank}-step-{step:03}.json"
                if layout[2] == 8:
                    receipt = read(path)
                    solo_attention = [sha(frame["stock"]) for frame in solo_cache[2]]
                    if ((receipt["rank"], receipt["step"], receipt["slot"]) != (rank, step, slot)
                            or receipt["solo"] != solo_attention or not receipt["stock_exact"]
                            or not receipt["peers_exact"] or receipt["live_cache_written"]
                            or set(receipt["variants"]) != {"query", "cache", "both"}):
                        raise ValueError("QSA7 factorial lost native stock, solo or peer evidence")
                    case["block7_qsa"]["native_factorial"] = {
                        name: [46 + i for i, (a,b) in enumerate(zip(hashes, solo_attention, strict=True)) if a != b]
                        for name, hashes in receipt["variants"].items()
                    }
                elif path.exists():
                    raise ValueError("QSA7 factorial unexpectedly reached the solo arm")

            if applied:
                path = observer / f"dictionary-qsa7-apply-rank-{rank}-step-{step:03}.json"
                solo_attention = [sha(item["stock"]) for item in solo_cache[2]]
                if layout[2] == 8:
                    receipt = read(path)
                    if receipt != dict(rank=rank, step=step, slot=slot, effective=solo_attention,
                                       peers_exact=True, live_cache_written=False):
                        raise ValueError("QSA7 combined application did not preserve peers or native cache")
                elif path.exists():
                    raise ValueError("QSA7 combined application reached the solo control")
                if fingerprint(observer, rank, step, slot, "qsa7.attention-result") != solo_attention:
                    raise ValueError("QSA7 effective attention did not match the authenticated solo rows")
            if applied or projection_applied:
                _, out = capture(observer, rank, *layout, sha(output_weight), family="qsa7", kind="out")
                if solo_out is None:
                    solo_out = out
                canonical, _ = certify_tiled_fp64_bf16_projection(out["input"], output_weight)
                if output_plan is not None:
                    if output_reference is None:
                        output_reference = canonical
                    if sha(out["input"]) != sha(solo_out["input"]) or sha(canonical) != sha(output_reference):
                        raise ValueError("QSA7 output certificate requires identical attention inputs")
                    output_arms.append(dict(slot=slot, rows=layout[2], stock_sha256=sha(out["stock"])))
                if output_projection_applied:
                    path = observer / f"dictionary-gdn7-out-apply-rank-{rank}-step-{step:03}.json"
                    if read(path) != dict(rank=rank, step=step, slot=slot, rows=layout[2], peers_exact=True,
                                          canonical_sha256=sha(canonical), stock_sha256=sha(out["stock"])):
                        raise ValueError("QSA7 output projection did not apply its certificate")
                    if fingerprint(observer, rank, step, slot, "qsa7.out_effective") != [sha(row) for row in canonical]:
                        raise ValueError("QSA7 output correction did not reach tensor-parallel reduction")
                case["block7_qsa"]["output_projection"] = dict(
                    input_sha256=sha(out["input"]), weight_sha256=sha(output_weight),
                    stock_sha256=sha(out["stock"]), canonical_sha256=sha(canonical),
                    input_words_changed=(out["input"].view(torch.int16) != solo_out["input"].view(torch.int16)).sum(1).tolist(),
                    stock_words_changed=(out["stock"].view(torch.int16) != solo_out["stock"].view(torch.int16)).sum(1).tolist(),
                    stock_words_from_canonical=(out["stock"].view(torch.int16) != canonical.view(torch.int16)).sum(1).tolist(),
                )

        if output_plan is not None:
            manifest = dict(rank=rank, positions=[46, 47, 48, 49], canonical_sha256=sha(output_reference),
                            input_sha256=sha(solo_out["input"]), weight_sha256=sha(output_weight),
                            arms=output_arms)
            for suffix, payload in (("manifest", json.dumps(manifest, sort_keys=True).encode()),
                                    ("raw", output_reference.contiguous().view(torch.uint8).numpy().tobytes())):
                path = output_plan / f"block7-out-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(payload)

        if projection_plan is not None:
            manifest = dict(rank=rank, positions=[46, 47, 48, 49], canonical_sha256=sha(exact[:, :4096]),
                            input_sha256=sha(solo_capture["input"]), weight_sha256=sha(weight[:4096]),
                            arms=projection_arms)
            for suffix, payload in (("manifest", json.dumps(manifest, sort_keys=True).encode()),
                                    ("raw", exact[:, :4096].contiguous().view(torch.uint8).numpy().tobytes())):
                path = projection_plan / f"block7-q-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(payload)

        if plan_dir is not None:
            meta, _, frames = solo_cache
            indices = [row["logical"].index(45) for row in meta["selected"]]
            query = torch.stack([frame["query"] for frame in frames])
            key, value = (frames[0][name][indices[0]].contiguous() for name in ("key", "value"))
            if any(sha(frame["key"][index]) != sha(key) or sha(frame["value"][index]) != sha(value)
                   for index, frame in zip(indices, frames, strict=True)):
                raise ValueError("QSA7 solo token-45 bytes differ across focal lookups")
            for kin in arms:
                if any(45 not in item["logical"] for item in kin["captures"]):
                    raise ValueError("QSA7 token 45 is absent from a frozen lookup")
            payload = b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in (query, key, value))
            manifest = dict(rank=rank, query_shape=list(query.shape), cache_shape=list(key.shape),
                            page_size=meta["page_size"], dtype=meta["dtype"], positions=[46, 47, 48, 49],
                            query_sha256=sha(query), key_sha256=sha(key), value_sha256=sha(value),
                            solo_attention=[sha(frame["stock"]) for frame in frames], arms=arms)
            for suffix, data in (("manifest", json.dumps(manifest, sort_keys=True).encode()), ("raw", payload)):
                path = plan_dir / f"qsa7-factorial-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(data)


def assess(root, control, checkpoint=None, split_applied=False, qsa_reference=False, qsa_applied=False, block5_frontier=False, block5_plan=None, block5_applied=False, block5_state_control=None, block6_frontier=False, block6_plan=None, block6_applied=False, block6_state_control=None, block6_factorial=False, block6_combined=False, block6_output_plan=None, block6_output_applied=False, block6_mlp_control=None, block6_mlp_plan=None, block6_mlp_applied=False, block7_qsa_control=None, block7_qsa_plan=None, block7_qsa_factorial=False, block7_qsa_applied=False):
    evidence = assess_producer(root, control)
    observer, frozen = (path / "panel-1/observer" for path in (root, control))
    frozen_placements, _ = assessed_placements(frozen)
    placements, _ = assessed_placements(observer)
    results = {}
    for rank, arms in evidence["ranks"].items():
        plan = read(observer / f"block4-canonical-rank{rank}.manifest")
        reports = []
        solo_output = None
        frontiers = compare_boundaries(observer, rank, placements)
        for case, arm, base, frontier in zip(arms, plan["arms"], frozen_placements, frontiers, strict=True):
            writer, step, slot, rows = (case[key] for key in ("writer_step", "step", "slot", "rows"))
            receipt = read(observer / f"dictionary-gdn4-canonical-rank-{rank}-step-{writer:03}.json")
            if receipt != dict(rank=rank, step=writer, frozen_step=arm["step"], slot=slot, rows=rows, positions=[44, 45],
                               stock_qkv_sha256=arm["stock_qkv_sha256"], effective_sha256=plan["canonical_sha256"],
                               untouched_rows_and_z_exact=True):
                raise ValueError("canonical application failed its placement and untouched-output gates")
            _, stock_input = read_projection(observer, rank, writer, slot, rows)
            _, convolution = read_convolution(observer, rank, writer, slot)
            if sha(stock_input) != arm["input_sha256"] or sha(convolution["input"]) != plan["canonical_sha256"]:
                raise ValueError("native convolution did not consume the authenticated canonical QKV")
            if solo_output is None:
                solo_output = convolution["output"]
            _, state = read_state(observer, rank, step, slot)
            recurrent_write = read(observer / f"dictionary-gdn4-writer-rank-{rank}-step-{writer:03}.json")
            if recurrent_write["written"][1]["full"] != sha(state):
                raise ValueError("canonical recurrent write differs from the subsequent read")
            report_path = f"target-verifier-rank-{rank}-step-{step:03}.json"
            raw = read(observer / report_path)
            original = read(frozen / f"target-verifier-rank-{rank}-step-{base[0]:03}.json")
            reports.append(dict(
                **case,
                remaining_frontier=frontier,
                convolution_output_exact_by_token=[sha(a) == sha(b) for a, b in zip(
                    convolution["output"], solo_output, strict=True)],
                canonical_qkv_exact=True,
                token45_write_matches_next_read=True,
                raw_logits_changed_from_frozen=raw["hashes"]["target_logits"] != original["hashes"]["target_logits"],
                accepted_wire_changed_from_frozen=raw["accepted_wire_hmac"] != original["accepted_wire_hmac"],
            ))
        results[rank] = reports
    if split_applied:
        verify_split_application(observer, placements)
    if checkpoint is not None:
        grade_block2_reference(observer, placements, checkpoint, results)
    if qsa_applied:
        verify_qsa_output_application(observer, placements)
    if qsa_reference:
        if checkpoint is None:
            raise ValueError("QSA reference grading requires the pinned checkpoint")
        grade_qsa_output_reference(observer, placements, checkpoint, results)
    if block5_frontier:
        if checkpoint is None:
            raise ValueError("block-five frontier requires the pinned checkpoint")
        grade_gdn_frontier(observer, placements, checkpoint, results, block5_plan, block5_applied,
                           block5_state_control)
    if block6_frontier:
        if checkpoint is None:
            raise ValueError("block-six frontier requires the pinned checkpoint")
        grade_gdn_frontier(observer, placements, checkpoint, results, block6_plan,
                           block6_applied, block6_state_control, layer=6,
                           output_plan=block6_output_plan, output_applied=block6_output_applied)
    if block6_factorial:
        if block6_state_control is None:
            raise ValueError("factorial grading requires the projection-only control")
        grade_block6_factorial(observer, placements, block6_state_control, results, block6_combined)
    if block6_combined:
        grade_block6_producers(observer, results, require_projection=block6_output_applied)
    if block6_mlp_control is not None:
        grade_block6_mlp(observer, placements, checkpoint, results, block6_mlp_control,
                         block6_mlp_plan, block6_mlp_applied)
    if block6_mlp_applied:
        grade_block7_boundaries(observer, placements, results)
    if block7_qsa_control is not None:
        grade_block7_qsa(observer, placements, checkpoint, results, block7_qsa_control, block7_qsa_plan, block7_qsa_factorial, block7_qsa_applied)
    return dict(ranks=results, block2_split_authenticated=split_applied, qsa_output_authenticated=qsa_applied, observer_off_positions_exact=evidence["observer_off_positions_exact"],
                restored_stream=evidence["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split-applied", action="store_true")
    parser.add_argument("--qsa-reference", action="store_true")
    parser.add_argument("--qsa-applied", action="store_true")
    parser.add_argument("--block5-frontier", action="store_true")
    parser.add_argument("--block5-plan", type=Path)
    parser.add_argument("--block5-applied", action="store_true")
    parser.add_argument("--block5-state-control", type=Path)
    parser.add_argument("--block6-frontier", action="store_true")
    parser.add_argument("--block6-plan", type=Path)
    parser.add_argument("--block6-applied", action="store_true")
    parser.add_argument("--block6-state-control", type=Path)
    parser.add_argument("--block6-factorial", action="store_true")
    parser.add_argument("--block6-combined", action="store_true")
    parser.add_argument("--block6-output-plan", type=Path)
    parser.add_argument("--block6-output-applied", action="store_true")
    parser.add_argument("--block6-mlp-control", type=Path)
    parser.add_argument("--block6-mlp-plan", type=Path)
    parser.add_argument("--block6-mlp-applied", action="store_true")
    parser.add_argument("--block7-qsa-control", type=Path)
    parser.add_argument("--block7-qsa-plan", type=Path)
    parser.add_argument("--block7-qsa-factorial", action="store_true")
    parser.add_argument("--block7-qsa-applied", action="store_true")
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))

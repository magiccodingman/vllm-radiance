"""Grade rank-local QSA15 projection capture against the pinned checkpoint."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_first_decode_boundaries import read
from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.conformance_reference import dense_attention
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qsa3_qkv import checkpoint_qkv, differing, digest
from replay_qkvz_family import checkpoint_weight
from assess_verifier_successor_qsa3_reference import out_weight
from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_checkpoint_weight


def exact_projection(inputs, weight):
    value, proof = certify_tiled_fp64_bf16_projection(inputs.unsqueeze(0), weight)
    words = sum(tile["fp64_interval_certified"] + tile["exact_rational_checks"] for tile in proof)
    if words != weight.shape[0]:
        raise ValueError("Reference did not cover the complete rank-local shard")
    return value[0]


def certify(run, trace, checkpoint, *, output=False, payload_dir=None, layer=15, stock_solo_dir=None):
    if stock_solo_dir is not None and (layer not in (22, 31) or output):
        raise ValueError("Stock solo payload export is scoped to the Block 22 and 31 input projection probes")
    if trace["run"] != run.name or not trace["stock_bracket_exact"]:
        raise ValueError("QSA capture does not match the frozen live trace")
    root = run / "observer/forced-mode"
    ranks = {}
    kind = f"qsa{layer}-out" if output else f"qsa{layer}"
    reader = out_weight if output else checkpoint_qkv
    input_site, output_site = ((f"qsa{layer}.projection-input", f"qsa{layer}.out_local") if output else
                               (f"layer{layer}.attention_input", f"qsa{layer}.raw-qkv"))
    gdn = layer in (16, 17, 20, 21, 22, 24)
    if gdn:
        kind = f"gdn{layer}-out" if output else f"gdn{layer}-qkvz"
        reader = out_weight if output else checkpoint_weight
        if layer == 16:
            input_site, output_site = (("gdn16.normalized", "gdn16.out_local") if output else
                                       ("successor.layer16.qkvz_input", "successor.layer16.qkvz_raw"))
        elif layer == 17:
            input_site, output_site = (("gdn17.projection_input", "gdn17.out_local") if output else
                                       ("layer17.attention_input", "gdn17.qkvz_raw"))
        else:
            input_site, output_site = ((f"gdn{layer}.normalized", f"gdn{layer}.out_local") if output else
                                       (f"layer{layer}.attention_input", f"gdn{layer}.qkvz_raw"))
    if layer in (20, 21):
        scopes = "carry20_21_boundaries"
    elif layer in (23, 24):
        scopes = "block23_24_boundaries"
    else:
        scopes = f"block{layer}_boundaries"
    byte_cap = {19: 160, 20: 224, 21: 224, 22: 224, 23: 272, 24: 272, 31: 304}.get(layer, 128) * 1024
    for rank in (0, 1):
        options = {"projection": "linear_attn.out_proj"} if gdn and output else {}
        weight = reader(checkpoint, rank, layer=layer, **options)
        packed = {}
        for placement, prefix in (("solo", "solo-"), ("grouped", "")):
            path = root / f"{prefix}first-decode-hc10-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, byte_cap)), weights_only=True)[kind]
            scope = trace[scopes][placement][str(rank)]
            if (frame["input"].shape != (2048,) or frame["output"].shape != (weight.shape[0],)
                    or frame["input"].dtype != torch.bfloat16 or frame["output"].dtype != torch.bfloat16
                    or digest(frame["input"]) != scope[input_site]["sha256"]
                    or digest(frame["output"]) != scope[output_site]["sha256"]
                    or frame["weight_sha256"] != digest(weight)):
                raise ValueError("QSA15 operand identity or live checkpoint shard changed")
            packed[placement] = frame
        solo, grouped = packed.values()
        same_input = not differing(solo["input"], grouped["input"])
        result = dict(same_input=same_input, weight_sha256=digest(weight),
                      stock_different_words=differing(solo["output"], grouped["output"]))
        if same_input:
            exact = exact_projection(solo["input"], weight)
            result.update(
                certified_words=exact.numel(), input_sha256=digest(solo["input"]), reference_sha256=digest(exact),
                stock_output_sha256={arm: digest(frame["output"]) for arm, frame in packed.items()},
                stock_vs_reference_indices={
                    arm: (frame["output"].view(torch.int16) != exact.view(torch.int16)).nonzero().flatten().tolist()
                    for arm, frame in packed.items()
                },
            )
            if not output:
                sections = (("q", 0, 4096), ("k", 4096, 4352), ("v", 4352, 4608))
                if gdn:
                    sections = (("q", 0, 1024), ("k", 1024, 2048), ("v", 2048, 4096), ("z", 4096, 6144))
                result["stock_changes_by_section"] = {
                    key: differing(solo["output"][lo:hi], grouped["output"][lo:hi])
                    for key, lo, hi in sections
                }
            if payload_dir is not None and result["stock_different_words"]:
                path = payload_dir / f"{kind}-rank-{rank}.bf16"
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(exact.contiguous().view(torch.uint8).numpy().tobytes())
        elif layer in (20, 21, 22, 23, 24, 31):
            references = {arm: exact_projection(frame["input"], weight) for arm, frame in packed.items()}
            result.update(
                reference_different_words=differing(references["solo"], references["grouped"]),
                matched_input_references={
                    arm: dict(
                        certified_words=reference.numel(),
                        input_sha256=digest(packed[arm]["input"]),
                        reference_sha256=digest(reference),
                        stock_output_sha256=digest(packed[arm]["output"]),
                        stock_vs_reference_indices=(
                            packed[arm]["output"].view(torch.int16) != reference.view(torch.int16)
                        ).nonzero().flatten().tolist(),
                    )
                    for arm, reference in references.items()
                },
            )
        if stock_solo_dir is not None:
            if not same_input or not result["stock_different_words"]:
                raise ValueError("Stock solo payload requires a matched differing projection")
            path = stock_solo_dir / f"{kind}-stock-solo-rank-{rank}.bf16"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(solo["output"].contiguous().view(torch.uint8).numpy().tobytes())
        ranks[str(rank)] = result
    return dict(run=run.name, position=trace["position"], restored_stream=trace["restored_stream"], ranks=ranks)


def certify_qsa7_window(run, trace, checkpoint, *, payload_dir=None):
    """Compare the position-50 native QSA7 output shards to exact BF16 rounding."""
    if (trace["run"] != run.name or not trace["stock_bracket_exact"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["restored_stream"]["done"]):
        raise ValueError("QSA7 operand run did not preserve the guarded window")
    root = run / "observer/forced-mode"
    ranks = {}
    reductions = {"solo": [], "grouped": []}
    reduced_hashes = {"solo": set(), "grouped": set()}
    for rank in (0, 1):
        weight = out_weight(checkpoint, rank, layer=7)
        weight_hash = digest(weight)
        frames = {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-50-rank-{rank}.json")
            frame_file = root / f"{prefix}first-decode-panel-qsa7-local-position-50-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(frame_file, 24 * 1024)), weights_only=True)
            boundaries = receipt["boundaries"]
            if ((receipt["rank"], receipt["position"], receipt["index"], receipt["native_rows"],
                 receipt["request_rows"]) != (rank, 50, 1, width, 4)
                    or set(frame) != {"input", "output", "weight_sha256"}
                    or frame["weight_sha256"] != weight_hash
                    or any(frame[name].shape != (2048,) or frame[name].dtype != torch.bfloat16
                           or digest(frame[name]) != boundaries[site]["sha256"]
                           for name, site in (("input", "qsa7.projection-input"),
                                              ("output", "qsa7.out_local")))
                    or boundaries["qsa7.out_effective"] != boundaries["qsa7.out_local"]):
                raise ValueError(f"QSA7 position-50 operand or rank geometry changed on {arm}, rank {rank}")
            frames[arm] = frame
            reductions[arm].append(frame["output"])
            reduced_hashes[arm].add(boundaries["qsa7.projection-output"]["sha256"])
        solo, grouped = frames.values()
        if differing(solo["input"], grouped["input"]):
            raise ValueError("QSA7 reference requires identical operands across placements")
        exact = exact_projection(solo["input"], weight)
        ranks[str(rank)] = dict(
            input_sha256=digest(solo["input"]), weight_sha256=weight_hash,
            reference_sha256=digest(exact), certified_words=exact.numel(),
            stock_different_words=differing(solo["output"], grouped["output"]),
            stock_output_sha256={arm: digest(frame["output"]) for arm, frame in frames.items()},
            stock_vs_reference_indices={
                arm: (frame["output"].view(torch.int16) != exact.view(torch.int16)).nonzero().flatten().tolist()
                for arm, frame in frames.items()
            },
        )
        if payload_dir is not None:
            if differing(solo["output"], exact) or not ranks[str(rank)]["stock_different_words"]:
                raise ValueError("QSA7 causal payload requires exact stock solo and divergent grouped output")
            path = payload_dir / f"qsa7-position-50-rank-{rank}.bf16"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(exact.contiguous().view(torch.uint8).numpy().tobytes())
    reduced_exact = {
        arm: reduced_hashes[arm] == {digest((parts[0].float() + parts[1].float()).to(torch.bfloat16))}
        for arm, parts in reductions.items()
    }
    return dict(run=run.name, position=50, ranks=ranks, native_reduction_matches_rounded_sum=reduced_exact)


def certify_post_packed(run, trace, checkpoint, *, payload_dir=None, residual=False, combined=False, successor=False, qsa23_gdn6=False, successor_operands=False, later=False, late_gdn=None, gdn30_after=False, qsa31_after=False, gdn38_output=False, qsa_successor_output=None, gdn36_successor=False, gdn10_position52=False, gdn20_position52=False, gdn21_position52=False, gdn25_position52=False, later_gdn_family=False, gdn1_later_output=False, gdn32_output=False, tail_family_output=False, gdn6_later_output=False):
    """Certify the three rank-local output projections captured after joint QKV correction."""
    heldout_gdn = gdn10_position52 or gdn20_position52 or gdn21_position52 or gdn25_position52
    heldout = heldout_gdn or later_gdn_family or gdn1_later_output or gdn32_output or tail_family_output or gdn6_later_output
    expected_receipts = 24 if successor_operands or later or late_gdn or qsa31_after or gdn38_output or qsa_successor_output or gdn36_successor else 20 if successor or qsa23_gdn6 else 12 if combined else 8
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["stock_bracket_exact"]
            or (not heldout and len(trace["packed_causal_receipts"]) != expected_receipts)):
        raise ValueError("Output frontiers require the graded joint QKV panel")
    root = run / "observer/forced-mode"
    frontiers = (
        (2, 51, "linear_attn.out_proj", "gdn.normalized", "gdn.out_local", "gdn.out_reduced"),
        (3, 52, "self_attn.o_proj", "qsa.projection-input", "qsa.out_local", "qsa.out_reduced"),
        (17, 50, "linear_attn.out_proj", "gdn17.normalized", "gdn17.out_local", "gdn17.out_reduced"),
    )
    if residual:
        if set(trace["frontier_output_receipts"]) != {"3", "17"}:
            raise ValueError("Residual certificate requires the two validated output interventions")
        frontiers = (
            (5, 52, "linear_attn.out_proj", "gdn5.normalized", "gdn5.out_local", "gdn5.out_reduced"),
            (15, 51, "self_attn.o_proj", "qsa15.projection-input", "qsa15.out_local", "qsa15.out_reduced"),
        )
    if combined:
        if set(trace["frontier_output_receipts"]) != {"3", "5", "15", "17"}:
            raise ValueError("Combined frontier certificate requires the graded residual intervention")
        frontiers = (
            (18, 50, "linear_attn.out_proj", "gdn18.normalized", "gdn18.out_local", "gdn18.out_reduced"),
        )
    if successor:
        if not all("different_successor_output_boundaries" in trace["score_window"][str(pos)]
                   for pos in (50, 51, 52)):
            raise ValueError("Successor certificate requires the graded passive trace")
        frontiers = (
            (17, 51, "linear_attn.out_proj", "gdn17.projection_input", "gdn17.out_local", "gdn17.out_reduced"),
        )
    if qsa23_gdn6:
        if not trace["qsa23_gdn6_frozen"] or len(trace["gdn17_out_receipts"]) != 4:
            raise ValueError("Projection certificate requires the graded Block 23 and Block 6 capture")
        frontiers = (
            (23, 50, "self_attn.o_proj", "qsa23.projection-input", "qsa23.out_local", "qsa23.out_reduced"),
        )
    if successor_operands:
        if not trace["successor_operands_frozen"] or len(trace["qsa23_receipts"]) != 4:
            raise ValueError("Successor projections require the graded capture and Block 23 receipts")
        frontiers = (
            (19, 51, "self_attn.o_proj", "qsa19.projection-input", "qsa19.out_local", "qsa19.out_reduced"),
        )
    if later:
        if not trace["later_projections_frozen"] or len(trace["successor_projection_receipts"]) != 8:
            raise ValueError("Later projections require the graded frozen Block 21 and 27 capture")
        frontiers = (
            (21, 51, "linear_attn.out_proj", "gdn21.normalized", "gdn21.out_local", "gdn21.out_reduced"),
            (27, 50, "self_attn.o_proj", "qsa27.projection-input", "qsa27.out_local", "qsa27.out_reduced"),
        )
    if gdn36_successor:
        if not trace["block36_successor_frozen"]:
            raise ValueError("Block 36 output certification requires the graded successor trace")
        frontiers = (
            (36, 51, "linear_attn.out_proj", "gdn36.normalized", "gdn36.out_local", "gdn36.out_reduced"),
        )
    if heldout_gdn:
        layer = 25 if gdn25_position52 else 21 if gdn21_position52 else 20 if gdn20_position52 else 10
        if gdn25_position52 and (
            len(trace["block21_projection_receipts"]) != 6
            or len(trace["block21_projection_effective_exact"]) != 2
            or not all(cell["exit.21"] for cell in trace["block21_projection_effective_exact"].values())
        ):
            raise ValueError("Block 25 output certificate requires the graded Block 21 causal replay")
        if gdn21_position52 and len(trace["block21_history_receipts"]) != 2:
            raise ValueError("Block 21 output certificate requires the verified native history replay")
        first_exits = {int(rank): sites[:1] for rank, sites in trace["position52_decoder_differences"].items()}
        if len(trace["recurrence_receipts"]) != 2 or first_exits != {0: [f"exit.{layer}"], 1: [f"exit.{layer}"]}:
            raise ValueError(f"Block {layer} certificate requires the graded position 52 recurrence frontier")
        frontiers = (
            (layer, 52, "linear_attn.out_proj", f"gdn{layer}.normalized",
             f"gdn{layer}.out_local", f"gdn{layer}.out_reduced"),
        )
    if gdn38_output:
        if not trace["block38_residual_frozen"]:
            raise ValueError("Block 38 output certification requires the graded residual trace")
        frontiers = (
            (38, 50, "linear_attn.out_proj", "gdn38.normalized", "gdn38.out_local", "gdn38.out_reduced"),
        )
    if qsa31_after or qsa_successor_output:
        layer = qsa_successor_output or 31
        key = f"qsa{layer}_successor_receipts" if qsa_successor_output else "qsa31_grouped_receipts"
        position = 51 if qsa_successor_output else 50
        if len(trace[key]) != 4:
            raise ValueError(f"Block {layer} output certification requires the graded packed replay")
        frontiers = (
            (layer, position, "self_attn.o_proj", f"qsa{layer}.projection-input", f"qsa{layer}.out_local", f"qsa{layer}.projection-output"),
        )
    if late_gdn:
        if late_gdn == 28:
            prior_exact = len(trace["gdn21_entry_state"]) == 2
        elif gdn30_after:
            prior_exact = len(trace["gdn30_receipts"]) == 4
        else:
            prior_exact = trace["gdn30_operators_frozen"] and len(trace["shared28_receipts"]) == 2
        if len(trace["later_projection_receipts"]) != 6 or not prior_exact:
            raise ValueError(f"Block {late_gdn} certificate requires the graded state and projection trace")
        site = f"gdn{late_gdn}"
        frontiers = (
            (late_gdn, 50, "linear_attn.out_proj", f"{site}.normalized", f"{site}.out_local", f"{site}.out_reduced"),
        )
    if later_gdn_family:
        exits = trace["first_mismatched_block_exits"]
        if (len(trace["combined_projection_receipts"]) != 2
                or any(set(exits[pos].values()) != {layer} for pos, layer in ((52, 28), (58, 0), (60, 0)))):
            raise ValueError("Later GDN output certificates require the graded combined replay frontier")
        frontiers = tuple(
            (layer, pos, "linear_attn.out_proj", f"gdn{layer}.normalized",
             f"gdn{layer}.out_local", f"gdn{layer}.out_reduced")
            for layer, pos in ((28, 52), (0, 58), (0, 60))
        )
    if gdn1_later_output:
        if len(trace["qsa3_causal_receipts"]) != 2 or len(trace["combined_projection_receipts"]) != 2:
            raise ValueError("Later Block 1 output capture requires the combined QSA replay")
        frontiers = tuple(
            (1, pos, "linear_attn.out_proj", "gdn1.normalized", "gdn1.out_local", "gdn1.out_reduced")
            for pos in (58, 61)
        )
    if gdn32_output:
        if set(trace["first_mismatched_block_exits"][52].values()) != {32}:
            raise ValueError("Block 32 output certificate requires the graded position 52 frontier")
        frontiers = ((32, 52, "linear_attn.out_proj", "gdn32.normalized",
                      "gdn32.out_local", "gdn32.out_reduced"),)
    if tail_family_output:
        if len(trace["gdn32_k_receipts"]) != 2 or len(trace["shared_causal"]) != 2:
            raise ValueError("Tail family output certificate requires the graded recurrent and shared controls")
        frontiers = tuple(
            (2, pos, "linear_attn.out_proj", "gdn.normalized", "gdn.out_local", "gdn.out_reduced")
            for pos in (55, 56, 60, 62, 63)
        )
        if (root / "first-decode-panel-gdn37-position52").is_file():
            frontiers += ((37, 52, "linear_attn.out_proj", "gdn37.normalized", "gdn37.out_local", "gdn37.out_reduced"),)
    if gdn6_later_output:
        if (not trace["position52_full_logits_exact"] or len(trace["gdn45_packed_receipts"]) != 2
                or set(trace["first_mismatched_block_exits"]["53"].values()) != {7}):
            raise ValueError("Block 6 output certification requires the graded Block 5 frontier")
        frontiers = (
            (6, 53, "linear_attn.out_proj", "gdn6.normalized", "gdn6.out_local", "gdn6.out_reduced"),
        )
    result = []
    for layer, pos, projection, input_site, stock_site, reduced_site in frontiers:
        ranks = {}
        outputs = {"solo": [], "grouped": []}
        reduced = {"solo": set(), "grouped": set()}
        for rank in (0, 1):
            weight = out_weight(checkpoint, rank, layer=layer, projection=projection)
            frames, refs = {}, {}
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                base = f"{prefix}first-decode-panel-post-packed-layer-{layer}-position-{pos}-rank-{rank}.pt"
                receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
                frame = torch.load(BytesIO(private_bytes(root / base, 24 * 1024)), weights_only=True)
                sites = receipt["boundaries"]
                index = (pos - 49) % 4 if (later_gdn_family or gdn1_later_output or tail_family_output or gdn6_later_output) else pos - 49
                if ((frame["layer"], frame["rank"], frame["position"], frame["rows"], frame["index"])
                        != (layer, rank, pos, width, index)
                        or (receipt["rank"], receipt["position"], receipt["native_rows"], receipt["index"],
                            receipt["request_rows"]) != (rank, pos, width, index, 4)
                        or frame["weight_sha256"] != digest(weight)
                        or any(frame[key].shape != (2048,) or frame[key].dtype != torch.bfloat16
                               or digest(frame[key]) != sites[tap]["sha256"]
                               for key, tap in (("input", input_site), ("output", stock_site)))):
                    raise ValueError(f"Live output frontier changed descriptor or checkpoint: {layer}, {arm}, {rank}")
                frames[arm] = frame
                refs[arm] = exact_projection(frame["input"], weight)
                value = frame["output"]
                if gdn30_after and rank == 1:
                    cell = read(root / "gdn30-out-causal-certificate.json")
                    payload = cell["payload"]
                    raw = private_bytes(root / payload["name"], 4096)
                    value = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                    if value.shape != (2048,) or digest(value) != sites["gdn30.effective_out_causal"]["sha256"]:
                        raise ValueError("Block 30 effective output no longer matches the graded reduction operand")
                outputs[arm].append(value)
                reduced[arm].add(sites[reduced_site]["sha256"])
            a, b = frames["solo"], frames["grouped"]
            ranks[str(rank)] = dict(
                input_exact=not differing(a["input"], b["input"]), weight_sha256=digest(weight),
                stock_different_words=differing(a["output"], b["output"]),
                reference_different_words=differing(refs["solo"], refs["grouped"]),
                certified_words_per_arm=2048,
                stock_vs_reference_indices={
                    arm: (frame["output"].view(torch.int16) != refs[arm].view(torch.int16)).nonzero().flatten().tolist()
                    for arm, frame in frames.items()
                },
            )
            if (payload_dir is not None and not (gdn30_after and rank == 1) and ranks[str(rank)]["input_exact"]
                    and ranks[str(rank)]["stock_different_words"]):
                exact = refs["solo"].contiguous()
                if differing(refs["solo"], refs["grouped"]) or (not (residual or combined or successor or qsa23_gdn6 or successor_operands or later or late_gdn or qsa31_after or gdn38_output or qsa_successor_output or gdn36_successor or heldout) and differing(a["output"], exact)):
                    raise ValueError("Output repair requires one exact reference for matched inputs")
                name = f"post-packed-out-layer-{layer}-position-{pos}-rank-{rank}.bf16"
                path = payload_dir / name
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(exact.view(torch.uint8).numpy().tobytes())
                ranks[str(rank)]["payload"] = dict(
                    name=name, reference_sha256=digest(exact), input_sha256=digest(a["input"]),
                    stock_sha256={arm: digest(frame["output"]) for arm, frame in frames.items()},
                )
        result.append(dict(
            layer=layer, position=pos, ranks=ranks,
            reduced_equals_rounded_stock_sum={
                arm: hashes == {digest((outputs[arm][0].float() + outputs[arm][1].float()).to(torch.bfloat16))}
                for arm, hashes in reduced.items()
            },
        ))
    packed = certify_residual_packed(root, checkpoint, payload_dir=payload_dir) if residual else None
    qsa_packed = certify_combined_qsa15(root, checkpoint, payload_dir=payload_dir) if combined else None
    if qsa23_gdn6:
        return dict(
            run=run.name, results=result,
            packed_gdn6=certify_residual_packed(root, checkpoint, payload_dir=payload_dir,
                                               layer=6, selected_positions=(52,)),
            packed_qsa23=certify_combined_qsa15(root, checkpoint, payload_dir=payload_dir,
                                                 layer=23, position=50),
        )
    if successor_operands:
        return dict(
            run=run.name, results=result,
            packed_gdn25=certify_residual_packed(root, checkpoint, payload_dir=payload_dir,
                                                layer=25, selected_positions=(50,), full_packed=True),
            packed_qsa19=certify_combined_qsa15(root, checkpoint, payload_dir=payload_dir,
                                                 layer=19, position=51),
        )
    if later:
        return dict(
            run=run.name, results=result,
            packed_gdn21=certify_residual_packed(root, checkpoint, payload_dir=payload_dir,
                                                layer=21, selected_positions=(51,), full_packed=True),
            packed_qsa27=certify_combined_qsa15(root, checkpoint, payload_dir=payload_dir,
                                                 layer=27, position=50),
        )
    if gdn36_successor:
        return dict(run=run.name, results=result,
                    packed=certify_residual_packed(root, checkpoint, layer=36,
                                                  selected_positions=(51,), full_packed=True, payload_dir=payload_dir))
    if gdn30_after or qsa31_after or gdn38_output or qsa_successor_output or gdn10_position52 or gdn20_position52 or gdn21_position52:
        return dict(run=run.name, results=result, after_packed=True)
    if late_gdn:
        return {
            "run": run.name, "results": result,
            f"packed_gdn{late_gdn}": certify_residual_packed(
                root, checkpoint, payload_dir=payload_dir, layer=late_gdn,
                selected_positions=(50,), full_packed=True,
            ),
        }
    return dict(run=run.name, results=result, packed_gdn17=packed, packed_qsa15=qsa_packed)



def certify_head48_gdn20(run, trace, checkpoint, payload_dir):
    """Certify the next recurrence and output projection from the same qualified capture."""
    from assess_score_window_convolution import capture, convolution_weight

    if (len(trace["prefill_head_receipts"]) != 4 or 48 in trace["different_logit_positions"]
            or len(trace["block19_receipts"]) != 4):
        raise ValueError("Block 20 replay requires the graded prefill head and Block 19 corrections")
    root = run / "observer/forced-mode"
    ranks = {}
    for rank in (0, 1):
        frames, packets = {}, {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            conv = capture(root, 20, rank, arm, convolution_weight(checkpoint, rank, 20), with_frame=True)
            name = f"{prefix}first-decode-panel-gdn20-recurrence-position-49-rank-{rank}.pt"
            packet = torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
            qkv = torch.cat([packet["operands"][key].reshape(rows, -1) for key in ("q", "k", "v")], dim=1)
            if ((packet["position"], packet["rank"], packet["rows"], packet["counts"])
                    != (49, rank, rows, conv["accepted"]) or differing(qkv, conv["output"])):
                raise ValueError("Block 20 recurrent packet changed the captured convolution output")
            for index in range(4):
                receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{49+index}-rank-{rank}.json")
                if digest(packet["output"][0, index]) != receipt["boundaries"]["gdn20.recurrent"]["sha256"]:
                    raise ValueError("Block 20 recurrent output lost its observed row")
            frames[arm], packets[arm] = conv, packet

        def slots(packet, name):
            indices = [packet["slots"].index(slot) for owner in packet["indices"] for slot in owner]
            return packet[name][indices]

        a, b = frames.values()
        solo, grouped = packets.values()
        ranks[rank] = dict(
            convolution_input_differences=[differing(x, y) for x, y in zip(a["input"][:4], b["input"][:4], strict=True)],
            convolution_output_differences=[differing(x, y) for x, y in zip(a["output"][:4], b["output"][:4], strict=True)],
            recurrent_output_differences=[differing(x, y) for x, y in
                                          zip(solo["output"][0, :4], grouped["output"][0, :4], strict=True)],
            focal_entry_state_exact=digest(slots(solo, "initial")[solo["counts"][0]-1])
                                  == digest(slots(grouped, "initial")[grouped["counts"][0]-1]),
            focal_written_state_exact=digest(slots(solo, "written")) == digest(slots(grouped, "written")[:4]),
        )
    return dict(run=run.name, restored_stream=trace["restored_stream"], stock_bracket_exact=True,
                peer_full_logit_rows_exact=16, recurrence=ranks,
                output=certify_post_packed(run, trace, checkpoint, payload_dir=payload_dir,
                                           gdn20_position52=True)["results"])



def certify_gdn21_position52_outputs(run, trace, checkpoint, payload_dir):
    """Certify the rank-local output paths remaining after native history convergence."""
    root = run / "observer/forced-mode"
    return dict(run=run.name, restored_stream=trace["restored_stream"],
                stock_bracket_exact=trace["stock_bracket_exact"], peer_full_logit_rows_exact=trace["peer_full_logit_rows_exact"],
                output=certify_post_packed(run, trace, checkpoint, payload_dir=payload_dir,
                                           gdn21_position52=True)["results"],
                shared={kind: certify_shared_projection(root, checkpoint, layer=21, position=52, kind=kind,
                                                        payload_dir=payload_dir)
                        for kind in ("gate-up", "down")})

def certify_combined_qsa15(root, checkpoint, *, payload_dir=None, layer=15, position=51):
    ranks = {}
    qsa_site = "qsa" if layer == 3 else f"qsa{layer}"
    input_site = f"layer{layer}.attention_input" if layer in (19, 27) else f"{qsa_site}.input"
    for rank in (0, 1):
        weight = checkpoint_qkv(checkpoint, rank, layer=layer)
        frames, refs = {}, {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            raw = root / f"{prefix}first-decode-panel-combined-qsa{layer}-position-{position}-rank-{rank}.pt"
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{position}-rank-{rank}.json")
            frame = torch.load(BytesIO(private_bytes(raw, 24 * 1024)), weights_only=True)
            sites = receipt["boundaries"]
            if ((frame["rank"], frame["position"], frame["rows"], frame["index"]) != (rank, position, width, (position - 49) % 4)
                    or (receipt["rank"], receipt["position"], receipt["native_rows"], receipt["index"],
                        receipt["request_rows"]) != (rank, position, width, (position - 49) % 4, 4)
                    or frame["input"].shape != (2048,) or frame["output"].shape != (4608,)
                    or any(frame[name].dtype != torch.bfloat16 for name in ("input", "output"))
                    or frame["weight_sha256"] != digest(weight)
                    or digest(frame["input"]) != sites[input_site]["sha256"]
                    or digest(frame["output"]) != sites[f"{qsa_site}.raw-qkv"]["sha256"]):
                raise ValueError("Block 15 packed QSA frontier lost its native operand identity")
            frames[arm] = frame
            refs[arm] = exact_projection(frame["input"], weight)
        solo, grouped = frames.values()
        ranks[str(rank)] = dict(
            weight_sha256=digest(weight), input_exact=not differing(solo["input"], grouped["input"]),
            certified_words_per_arm=4608,
            stock_different_words=differing(solo["output"], grouped["output"]),
            reference_different_words=differing(refs["solo"], refs["grouped"]),
            stock_vs_reference_indices={
                arm: (frame["output"].view(torch.int16) != refs[arm].view(torch.int16)).nonzero().flatten().tolist()
                for arm, frame in frames.items()
            },
        )
        cell = ranks[str(rank)]
        if payload_dir is not None and cell["input_exact"] and cell["stock_different_words"]:
            exact = refs["solo"].contiguous()
            if differing(exact, refs["grouped"]) or (layer == 15 and differing(solo["output"], exact)):
                raise ValueError("Block 15 packed intervention requires an exact stock-solo reference")
            name = f"qsa{layer}-packed-position-{position}-rank-{rank}.bf16"
            path = payload_dir / name
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(exact.view(torch.uint8).numpy().tobytes())
            cell["payload"] = dict(
                name=name, reference_sha256=digest(exact), input_sha256=digest(solo["input"]),
                stock_sha256={arm: digest(frame["output"]) for arm, frame in frames.items()},
            )
    return ranks


def certify_residual_packed(root, checkpoint, *, payload_dir=None, layer=17, selected_positions=(49, 50),
                            full_packed=False, selected_ranks=(0, 1), wave=49):
    input_site = {32: "frontier32.attention_input", 36: "layer36.attn_hc_mixed", 37: "frontier37.attention_input"}.get(
        layer, f"layer{layer}.attention_input",
    )
    scored = 3 if wave == 61 else 4
    if not all(wave <= pos < wave + scored for pos in selected_positions):
        raise ValueError("Packed projection positions escape the scored wave")
    ranks = {}
    for rank in selected_ranks:
        weight = checkpoint_weight(checkpoint, rank, layer)
        weight_sha256 = digest(weight)
        frames = {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            name = f"{prefix}first-decode-panel-gdn-packed-operands-layer-{layer}-position-{wave}-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(root / name, 128 * 1024)), weights_only=True)
            if ((frame["layer"], frame["position"], frame["rank"], frame["rows"]) != (layer, wave, rank, width)
                    or frame["weight_sha256"] != weight_sha256
                    or frame["input"].shape != (scored, 2048) or frame["output"].shape != (scored, 6144)
                    or any(frame[part].dtype != torch.bfloat16 for part in ("input", "output"))):
                raise ValueError("Block 17 packed checkpoint descriptor changed")
            for pos in selected_positions:
                receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
                sites = receipt["boundaries"]
                packed_site = "gdn18.qkvz_stock" if layer == 18 else f"gdn{layer}.qkvz_raw"
                qkv_site = "gdn.qkv" if layer == 2 else f"gdn{layer}.qkv"
                captured = frame["output"][pos - wave]
                if layer in (2, 4, 5):
                    z_site = "gdn.z" if layer == 2 else f"gdn{layer}.z"
                    packed_matches = digest(captured[4096:]) == sites[z_site]["sha256"]
                else:
                    packed_matches = digest(captured) == sites[packed_site]["sha256"]
                if (digest(frame["input"][pos - wave]) != sites[input_site]["sha256"]
                        or not packed_matches or digest(captured[:4096]) != sites[qkv_site]["sha256"]):
                    raise ValueError(f"Block {layer} packed projection does not bind the observed convolution input")
            frames[arm] = frame
        positions = {}
        causal_rows = []
        for pos in selected_positions:
            index = pos - wave
            a, b = frames["solo"], frames["grouped"]
            refs = {arm: exact_projection(frame["input"][index], weight) for arm, frame in frames.items()}
            positions[str(pos)] = dict(
                input_exact=not differing(a["input"][index], b["input"][index]),
                stock_qkv_different_words=differing(a["output"][index, :4096], b["output"][index, :4096]),
                reference_qkv_different_words=differing(refs["solo"][:4096], refs["grouped"][:4096]),
                stock_vs_reference_indices={
                    arm: (frame["output"][index].view(torch.int16) != refs[arm].view(torch.int16)).nonzero().flatten().tolist()
                    for arm, frame in frames.items()
                },
            )
            cell = positions[str(pos)]
            if full_packed:
                cell["stock_different_words"] = differing(a["output"][index], b["output"][index])
                cell["reference_different_words"] = differing(refs["solo"], refs["grouped"])
                if payload_dir is not None and cell["input_exact"] and cell["stock_different_words"]:
                    if cell["reference_different_words"]:
                        raise ValueError("Full packed projection lacks a common certified reference")
                    name = f"gdn-qkvz-layer-{layer}-position-{pos}-rank-{rank}.bf16"
                    exact = refs["solo"].contiguous()
                    fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(exact.view(torch.uint8).numpy().tobytes())
                    cell["weight_sha256"] = weight_sha256
                    cell["payload"] = dict(
                        name=name, reference_sha256=digest(exact), input_sha256=digest(a["input"][index]),
                        stock_sha256={arm: digest(frame["output"][index]) for arm, frame in frames.items()},
                    )
            elif (payload_dir is not None and cell["input_exact"] and cell["stock_qkv_different_words"]):
                exact = refs["solo"][:4096].contiguous()
                if differing(exact, refs["grouped"][:4096]):
                    raise ValueError("Block 17 matched inputs disagree in the independent reference")
                name = f"gdn-qkv-layer-{layer}-position-{pos}-rank-{rank}.bf16"
                path = payload_dir / name
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(exact.view(torch.uint8).numpy().tobytes())
                causal_rows.append(dict(
                    position=pos, payload=name, reference_sha256=digest(exact), input_sha256=digest(a["input"][index]),
                    arms={
                        arm: dict(packed_sha256=digest(frame["output"][index]),
                                  coordinates=[i for i in cell["stock_vs_reference_indices"][arm] if i < 4096])
                        for arm, frame in frames.items()
                    },
                ))
        ranks[str(rank)] = dict(weight_sha256=weight_sha256, positions=positions, causal_rows=causal_rows)
    return ranks


def certify_moe5_gdn18(run, trace, checkpoint, *, payload_dir=None):
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or len(trace["packed_causal_receipts"]) != 12):
        raise ValueError("MoE and GDN certificate requires the graded combined replay")
    row = trace["score_window"]["52"]["different_moe5_gdn18_boundaries"]
    return dict(
        run=run.name, moe5_position=52,
        moe5_different_boundaries={rank: [site for site in sites if site.startswith("mlp5.")]
                                   for rank, sites in row.items()},
        packed_gdn18=certify_residual_packed(run / "observer/forced-mode", checkpoint,
                                             payload_dir=payload_dir, layer=18),
    )


def certify_shared_projection(root, checkpoint, *, layer, position, kind, payload_dir=None):
    if (layer, kind) == (5, "gate-up"):
        input_site, output_site, stem = "layer5.mlp_input", "shared5.gate_up", "shared5-projection"
    elif layer in (1, 3) and kind in ("gate-up", "down"):
        input_site = f"later_mlp{layer}." + ("shared_input" if kind == "gate-up" else "shared_down_input")
        output_site = f"later_mlp{layer}.shared_{kind.replace('-', '_')}"
        stem = f"shared{layer}-{kind}-projection"
    elif layer in (14, 21, 28, 30, 35, 36) and kind in ("gate-up", "down"):
        input_site = f"mlp{layer}.shared_down_input" if kind == "down" else (
            f"mlp{layer}.experts_input" if layer in (14, 21) else f"mlp{layer}.input"
        )
        output_site = f"mlp{layer}.shared_{kind.replace('-', '_')}"
        stem = f"shared{layer}-{kind}-projection"
    else:
        raise ValueError(f"Unsupported shared projection witness: {layer}, {kind}")
    results = {}
    for rank in (0, 1):
        weight = shared_checkpoint_weight(checkpoint, rank, kind, layer=layer)
        frames, refs = {}, {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            raw = root / f"{prefix}first-decode-panel-{stem}-position-{position}-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(raw, 16 * 1024)), weights_only=True)
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{position}-rank-{rank}.json")
            sites = receipt["boundaries"]
            if ((frame["rank"], frame["position"], frame["rows"], frame["index"]) != (rank, position, width, (position - 49) % 4)
                    or (receipt["rank"], receipt["position"], receipt["native_rows"], receipt["index"])
                    != (rank, position, width, (position - 49) % 4)
                    or frame["input"].shape != (weight.shape[1],) or frame["output"].shape != (weight.shape[0],)
                    or frame["input"].dtype != torch.bfloat16 or frame["output"].dtype != torch.bfloat16
                    or frame["weight_sha256"] != digest(weight)
                    or digest(frame["input"]) != sites[input_site]["sha256"]
                    or digest(frame["output"]) != sites[output_site]["sha256"]):
                raise ValueError("Shared projection capture changed its actual operands")
            frames[arm] = frame
            refs[arm] = exact_projection(frame["input"], weight)
        solo, grouped = frames.values()
        results[str(rank)] = dict(
            input_exact=not differing(solo["input"], grouped["input"]),
            stock_different_words=differing(solo["output"], grouped["output"]),
            reference_different_words=differing(refs["solo"], refs["grouped"]),
            weight_sha256=digest(weight),
            stock_vs_reference_indices={
                arm: (frame["output"].view(torch.int16) != refs[arm].view(torch.int16)).nonzero().flatten().tolist()
                for arm, frame in frames.items()
            },
        )
        cell = results[str(rank)]
        if payload_dir is not None and cell["input_exact"] and cell["stock_different_words"]:
            if cell["reference_different_words"]:
                raise ValueError("Shared gate-up witness has no common certified row")
            name = f"shared{layer}-{kind}-position-{position}-rank-{rank}.bf16"
            exact = refs["solo"].contiguous()
            fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(exact.view(torch.uint8).numpy().tobytes())
            cell["payload"] = dict(
                name=name, reference_sha256=digest(exact), input_sha256=digest(solo["input"]),
                stock_sha256={arm: digest(frame["output"]) for arm, frame in frames.items()},
            )
    return results


def certify_mlp14_position52(run, original, block10_before, predecessor, *, checkpoint, payload_dir=None):
    """Localize the first Block 14 MLP divergence and certify captured projections."""
    from assess_grouped_first_qkv_intervention import assess_block6_position52

    trace = assess_block6_position52(run, original, block10_before=block10_before)
    root = run / "observer/forced-mode"
    baseline = predecessor / "observer/forced-mode"
    for name in ("solo-trace-score.json", "peer-bracket.json"):
        if read(root / name) != read(baseline / name):
            raise ValueError("Block 14 observation changed the frozen raw-logit window")
    if {rank: sites[:1] for rank, sites in trace["position52_decoder_differences"].items()} != {
            0: ["exit.14"], 1: ["exit.14"]}:
        raise ValueError("Block 14 observation changed the graded decoder frontier")
    sites = ("experts_input", "router_logits", "routed_output", "shared_gate_up",
             "shared_down_input", "shared_down", "shared_gate", "shared_output")
    differences = {}
    for rank in (0, 1):
        solo, grouped = [
            read(root / f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json")["boundaries"]
            for prefix in ("solo-", "")
        ]
        if any(solo[key] != grouped[key] for key in ("exit.13", "layer14.attention_result", "layer14.mlp_input")):
            raise ValueError("Block 14 MLP observation no longer has matched upstream operands")
        differences[rank] = {site: solo[f"mlp14.{site}"] != grouped[f"mlp14.{site}"] for site in sites}
    return dict(run=run.name, predecessor=predecessor.name, restored_stream=trace["restored_stream"],
                stock_bracket_exact=True, peer_full_logit_rows_exact=16, differences=differences,
                projections={kind: certify_shared_projection(root, checkpoint, layer=14, position=52,
                                                             kind=kind, payload_dir=payload_dir)
                             for kind in ("gate-up", "down")})


def certify_shared5_gdn20(run, trace, checkpoint, *, payload_dir=None):
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or set(trace["qsa15_packed_causal_receipts"]) != {"solo", "grouped"}):
        raise ValueError("Shared and Block 20 certificates require the graded packed follow-up")
    root = run / "observer/forced-mode"
    results = certify_shared_projection(root, checkpoint, layer=5, position=52, kind="gate-up",
                                       payload_dir=payload_dir)
    if payload_dir is not None and any(cell["stock_different_words"] and "payload" not in cell
                                       for cell in results.values()):
        raise ValueError("Shared gate-up witness has no common certified row")
    return dict(run=run.name, shared5_position=52, shared5=results,
                packed_gdn20=certify_residual_packed(root, checkpoint, payload_dir=payload_dir,
                                                     layer=20, selected_positions=(50,)))

def certify_moe(run, trace, checkpoint, *, layer, payload_dir=None):
    expected = {"0:solo", "0:grouped", "1:solo", "1:grouped"} if layer == 36 else {"solo", "grouped"}
    after_gate_up = set(trace.get(f"shared{layer}_receipts", {})) == expected
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or not (trace.get("block21_successor_frozen" if layer == 21 else f"moe{layer}_operators_frozen")
                    or after_gate_up)):
        raise ValueError(f"Block {layer} shared certificate requires the graded operator probe or gate-up replay")
    root = run / "observer/forced-mode"
    position = 51 if layer in (21, 36) else 50
    return dict(run=run.name, position=position, after_gate_up=after_gate_up, shared={
        kind: certify_shared_projection(root, checkpoint, layer=layer, position=position, kind=kind,
                                        payload_dir=payload_dir)
        for kind in (("down",) if after_gate_up else ("gate-up", "down"))
    })



def compare_qsa_read(run, trace):
    """Compare actual selected operands and a dense algebraic reference by logical position."""
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or len(trace["packed_causal_receipts"]) != 8):
        raise ValueError("QSA cache read requires the graded joint intervention")
    root = run / "observer/forced-mode"
    results = {}
    for rank in (0, 1):
        arms, refs = {}, {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            raw = root / f"{prefix}first-decode-panel-qsa-cache-position-52-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(raw, 2 * 1024**2)), weights_only=True)
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json")
            logical = [n for n in frame["logical"] if n >= 0]
            dtype = {"torch.float8_e4m3fn": torch.float8_e4m3fn,
                     "torch.float8_e4m3fnuz": torch.float8_e4m3fnuz}.get(frame["cache_dtype"])
            if ((frame["rank"], frame["position"], frame["rows"], frame["index"], frame["owner"])
                    != (rank, 52, width, 3, 0)
                    or (receipt["rank"], receipt["position"], receipt["native_rows"], receipt["index"])
                    != (rank, 52, width, 3)
                    or dtype is None or not logical or len(set(logical)) != len(logical) or max(logical) > 52
                    or len(frame["physical_pages"]) != len(logical)
                    or frame["key"].shape[0] != len(logical) or frame["key"].shape != frame["value"].shape
                    or any(frame[key].dtype != torch.uint8 for key in ("key", "value"))
                    or digest(frame["stock"]) != receipt["boundaries"]["qsa.attention-result"]["sha256"]):
                raise ValueError("QSA cache operand receipt changed the selected owner or output")
            decoded = [frame[key].view(dtype).float().numpy() for key in ("key", "value")]
            refs[arm] = torch.from_numpy(dense_attention(frame["query"].float().numpy(), *decoded)).to(torch.bfloat16)
            arms[arm] = frame, {token: i for i, token in enumerate(logical)}
        solo, smap = arms["solo"]
        grouped, gmap = arms["grouped"]
        results[str(rank)] = dict(
            same_selector_order=solo["logical"] == grouped["logical"],
            solo_only_tokens=sorted(smap.keys() - gmap.keys()), grouped_only_tokens=sorted(gmap.keys() - smap.keys()),
            query_different_words=differing(solo["query"], grouped["query"]),
            shared_tokens_with_different_bytes={
                kind: {str(pos): int(torch.count_nonzero(solo[kind][smap[pos]] != grouped[kind][gmap[pos]]))
                       for pos in sorted(smap.keys() & gmap.keys())
                       if not torch.equal(solo[kind][smap[pos]], grouped[kind][gmap[pos]])}
                for kind in ("key", "value")
            },
            native_output_different_words=differing(solo["stock"], grouped["stock"]),
            cpu_reference_different_words=differing(refs["solo"], refs["grouped"]),
            native_vs_cpu_words={arm: differing(arms[arm][0]["stock"], ref) for arm, ref in refs.items()},
        )
    return dict(run=run.name, position=52, layer=3, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "trace", "checkpoint"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--out", action="store_true")
    fixture = parser.add_mutually_exclusive_group()
    for layer in (31, 35, 39):
        fixture.add_argument(f"--qsa{layer}-window", dest="qsa_window", action="store_const", const=layer)
    fixture.add_argument("--qsa31-output-after-packed", action="store_true")
    for layer in (31, 39):
        fixture.add_argument(f"--qsa{layer}-successor", dest="qsa_successor", action="store_const", const=layer)
    for layer in (31, 39):
        fixture.add_argument(f"--qsa{layer}-successor-output", dest="qsa_successor_output", action="store_const", const=layer)
    fixture.add_argument("--qsa7-window", action="store_true")
    fixture.add_argument("--post-packed", action="store_true")
    fixture.add_argument("--qsa-read", action="store_true")
    fixture.add_argument("--residual", action="store_true")
    fixture.add_argument("--combined", action="store_true")
    fixture.add_argument("--moe5-gdn18", action="store_true")
    fixture.add_argument("--shared5-gdn20", action="store_true")
    fixture.add_argument("--successor-output", action="store_true")
    fixture.add_argument("--qsa23-gdn6-operands", action="store_true")
    fixture.add_argument("--successor-operands", action="store_true")
    fixture.add_argument("--later-projections", action="store_true")
    for layer in (28, 30):
        fixture.add_argument(f"--gdn{layer}-projections", dest="late_gdn", action="store_const", const=layer)
    for layer in (21, 28, 30, 35, 36):
        fixture.add_argument(f"--moe{layer}", dest="moe", action="store_const", const=layer)
    fixture.add_argument("--gdn30-output-after-packed", action="store_true")
    fixture.add_argument("--gdn38-output", action="store_true")
    fixture.add_argument("--gdn36-successor-output", action="store_true")
    parser.add_argument("--payload-dir", type=Path)
    parser.add_argument("--stock-solo-dir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--block17", dest="layer", action="store_const", const=17, default=15)
    group.add_argument("--block16", dest="layer", action="store_const", const=16)
    group.add_argument("--block19", dest="layer", action="store_const", const=19)
    for layer in (20, 21, 22, 23, 24, 31):
        group.add_argument(f"--block{layer}", dest="layer", action="store_const", const=layer)
    args = parser.parse_args()
    torch.set_num_threads(2)
    trace = read(args.trace)
    if args.gdn36_successor_output:
        result = certify_post_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir,
                                     gdn36_successor=True)
    elif args.qsa_successor_output:
        result = certify_post_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir,
                                     qsa_successor_output=args.qsa_successor_output)
    elif args.qsa_successor:
        layer = args.qsa_successor
        preceding_gate, count = {31: ("gdn28_successor_receipts", 2), 39: ("shared36_receipts", 4)}[layer]
        if (trace["run"] != args.run.name or not trace[f"qsa{layer}_successor_frozen"]
                or not trace["restored_stream"]["done"] or not trace["stock_bracket_exact"]
                or trace["peer_full_logit_rows_exact"] != 16 or len(trace[preceding_gate]) != count):
            raise ValueError(f"Block {layer} successor certificate requires the graded passive capture")
        result = dict(run=args.run.name, position=51, packed=certify_combined_qsa15(
            args.run / "observer/forced-mode", args.checkpoint,
            payload_dir=args.payload_dir, layer=layer, position=51,
        ))
    elif args.gdn38_output:
        result = certify_post_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir,
                                     gdn38_output=True)
    elif args.qsa31_output_after_packed:
        result = certify_post_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir,
                                     qsa31_after=True)
    elif args.qsa_window:
        boundary = ("different_block39_operator_boundaries" if args.qsa_window == 39
                    else f"different_qsa{args.qsa_window}_operator_boundaries")
        if (trace["run"] != args.run.name or not trace["restored_stream"]["done"]
                or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
                or boundary not in trace["score_window"]["50"]):
            raise ValueError("QSA checkpoint replay requires the graded passive trace")
        result = dict(
            run=args.run.name, position=50,
            packed=certify_combined_qsa15(
                args.run / "observer/forced-mode", args.checkpoint,
                payload_dir=args.payload_dir, layer=args.qsa_window, position=50,
            ),
        )
    elif args.qsa_read:
        result = compare_qsa_read(args.run, trace)
    elif args.moe:
        result = certify_moe(args.run, trace, args.checkpoint, layer=args.moe, payload_dir=args.payload_dir)
    elif args.shared5_gdn20:
        result = certify_shared5_gdn20(args.run, trace, args.checkpoint, payload_dir=args.payload_dir)
    elif args.moe5_gdn18:
        result = certify_moe5_gdn18(args.run, trace, args.checkpoint, payload_dir=args.payload_dir)
    elif args.post_packed or args.residual or args.combined or args.successor_output or args.qsa23_gdn6_operands or args.successor_operands or args.later_projections or args.late_gdn or args.gdn30_output_after_packed:
        result = certify_post_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir,
                                     residual=args.residual, combined=args.combined, successor=args.successor_output,
                                     qsa23_gdn6=args.qsa23_gdn6_operands, successor_operands=args.successor_operands,
                                     later=args.later_projections, late_gdn=30 if args.gdn30_output_after_packed else args.late_gdn,
                                     gdn30_after=args.gdn30_output_after_packed)
    elif args.qsa7_window:
        result = certify_qsa7_window(args.run, trace, args.checkpoint, payload_dir=args.payload_dir)
    else:
        result = certify(args.run, trace, args.checkpoint, output=args.out, payload_dir=args.payload_dir,
                         layer=args.layer, stock_solo_dir=args.stock_solo_dir)
    print(json.dumps(result, indent=2))

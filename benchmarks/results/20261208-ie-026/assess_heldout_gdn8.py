"""Grade the first held-out GDN block after the live QSA correction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_qsa7 import capture, certified_tiles
from assess_heldout_qsa7_candidate import assess as assess_predecessor
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import digest


def boundaries(observer, rank, step, slot):
    sites = {}
    prefixes = ("gdn8.", "layer8.", "exit.07.", "exit.08.")
    for path in observer.glob(f"heldout-*-rank-{rank}-step-{step:03}.json"):
        site = path.name.removeprefix("heldout-").rsplit("-rank-", 1)[0]
        if not site.startswith(prefixes):
            continue
        record = read(path)
        if (record["rank"], record["step"], record["slot"], record["site"], len(record["sha256"])) != (
            rank, step, slot, site, 4
        ):
            raise ValueError(f"invalid boundary receipt for {site}")
        sites[site] = record["sha256"]
    required = {"exit.07.block", "exit.07.residual", "exit.07.injection",
                "gdn8.qkvz_input", "gdn8.qkvz_raw", "gdn8.recurrent",
                "gdn8.normalized", "gdn8.projection_input", "gdn8.out_local",
                "gdn8.out_reduced", "layer8.attention_input", "layer8.attention_result",
                "layer8.mlp_result", "exit.08.block"}
    if not required <= sites.keys():
        raise ValueError(f"missing held-out GDN boundary taps {sorted(required - sites.keys())}")
    return sites


def compare_projection(observer, rank, layouts, kind, weight, *, family="gdn8", first_position=45):
    identity, solo = capture(observer, rank, *layouts[0], digest(weight), family=family, kind=kind)
    result = []
    for layout in layouts[1:]:
        other_identity, mixed = capture(observer, rank, *layout, digest(weight), family=family, kind=kind)
        if other_identity != identity:
            raise ValueError("GDN comparator changed its authenticated verifier input")
        rows = []
        for index in range(4):
            x, y = [frame["input"][index:index + 1].view(torch.uint16).numpy() for frame in (solo, mixed)]
            a, b = [frame["stock"][index].view(torch.uint16).numpy() for frame in (solo, mixed)]
            equal_input = np.array_equal(x, y)
            record = dict(position=first_position + index, equal_input=equal_input,
                          stock_differences=int(np.count_nonzero(a != b)))
            if equal_input:
                tiles = list(certified_tiles(x, weight.view(torch.uint16).numpy()))
                exact = np.concatenate([part for _, part, _ in tiles])[0]
                record.update(exact_vs_solo=int(np.count_nonzero(a != exact)),
                              exact_vs_mixed=int(np.count_nonzero(b != exact)))
            rows.append(record)
        result.append(dict(step=layout[0], slot=layout[1], rows=layout[2], comparison=rows))
    return result


def seal_block9_qkvz(observer, checkpoint, plan, *, layer=9, kind="qkvz", family=None, ranks=(0, 1)):
    """Seal one exact packed reference per rank across the authenticated placements."""
    from assess_heldout_dictionary_ple_candidate import assessed_placements

    placements, sealed = assessed_placements(observer)
    if sealed is None:
        raise ValueError(f"Block {layer} canonical plan requires sealed placements")
    family = family or f"gdn{layer}"
    for rank in ranks:
        if kind == "qkvz":
            weight = checkpoint_weight(checkpoint, rank, layer)
        elif kind == "qkv" and family == f"qsa{layer}":
            from replay_qsa3_qkv import checkpoint_qkv

            weight = checkpoint_qkv(checkpoint, rank, layer=layer)
        elif kind == "out":
            projection = "self_attn.o_proj" if family == f"qsa{layer}" else "linear_attn.out_proj"
            weight = out_weight(checkpoint, rank, layer=layer, projection=projection)
        else:
            raise ValueError(f"Unsupported GDN projection reference {kind}")
        weight_digest = digest(weight)
        arms = []
        for layout in placements:
            _, slot, rows = layout
            live_identity, frame = capture(observer, rank, *layout, weight_digest,
                                           family=family, kind=kind)
            live_digest = digest(frame["input"])
            if not arms:
                identity, input_digest = live_identity, live_digest
                tiles = certified_tiles(frame["input"].view(torch.uint16).numpy(),
                                        weight.view(torch.uint16).numpy())
                exact = np.concatenate([part for _, part, _ in tiles])
            if (live_identity, live_digest) != (identity, input_digest):
                raise ValueError(f"Block {layer} {kind} left the identical-operand witness")
            arms.append(dict(slot=slot, rows=rows, stock_sha256=digest(frame["stock"])))
        if len({arm["stock_sha256"] for arm in arms}) < 2:
            raise ValueError(f"Block {layer} stock projection no longer exhibits a placement difference")
        prefix = plan / f"block{layer}-{kind}-rank{rank}"
        with prefix.with_suffix(".manifest").open("x") as stream:
            json.dump(dict(rank=rank, positions=[46, 47, 48, 49], arms=arms,
                           weight_sha256=weight_digest, input_sha256=input_digest,
                           canonical_sha256=digest(torch.from_numpy(exact).view(torch.bfloat16))), stream)
        with prefix.with_suffix(".raw").open("xb") as stream:
            stream.write(exact.astype("<u2", copy=False).tobytes())


def grade_block9_qkvz(root, control, predecessor, checkpoint):
    """Authenticate the packed intervention and regrade output at the corrected inputs."""
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_heldout_hc8 import grade_corrected_dictionary_down

    report = grade_corrected_dictionary_down(root, control)
    observer = root / "panel-1/observer"
    frozen = predecessor / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    prior, _ = assessed_placements(frozen)
    before_report = read(predecessor / "grade/gdn9-projections.json")
    for rank, cases in report["ranks"].items():
        rank_before = before_report["ranks"][str(rank)]
        prefix = observer / f"block9-qkvz-rank{rank}"
        manifest = prefix.with_suffix(".manifest").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text():
            raise ValueError("Block 9 QKVZ plan seal changed")
        plan = json.loads(manifest)
        raw = prefix.with_suffix(".raw").read_bytes()
        stride = 6144 * 2
        if len(raw) != 4 * stride or hashlib.sha256(raw).hexdigest() != plan["canonical_sha256"]:
            raise ValueError("Block 9 QKVZ reference bytes changed")
        expected = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        weight = checkpoint_weight(checkpoint, rank, 9)
        if digest(weight) != plan["weight_sha256"]:
            raise ValueError("Block 9 QKVZ checkpoint provenance changed")
        for layout, old_layout, case, before in zip(placements, prior, cases, rank_before, strict=True):
            step, slot, rows = layout
            old_step, old_slot, old_rows = old_layout
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("Block 9 QKVZ application changed placement")
            _, frame = capture(observer, rank, *layout, plan["weight_sha256"], family="gdn9", kind="qkvz")
            stock = digest(frame["stock"])
            arm = dict(slot=slot, rows=rows, stock_sha256=stock)
            if arm not in plan["arms"] or digest(frame["input"]) != plan["input_sha256"]:
                raise ValueError("Block 9 QKVZ did not reproduce the frozen stock operands")
            if fingerprint(observer, rank, step, slot, "gdn9.qkvz_effective") != expected:
                raise ValueError("Block 9 effective QKVZ differs from independent reference")
            receipt = read(observer / f"dictionary-gdn9-qkvz-apply-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, peers_exact=True, canonical_sha256=plan["canonical_sha256"], **arm):
                raise ValueError("Block 9 QKVZ peer or provenance check failed")
            for site in ("gdn9.qkvz_input", "gdn9.qkvz_raw"):
                if fingerprint(observer, rank, step, slot, site) != fingerprint(frozen, rank, old_step, old_slot, site):
                    raise ValueError(f"Block 9 QKVZ changed the frozen {site} tap")
            if case["native_consumer_states"][9]["read"] != before["native_consumer_states"]["9"]["read"]:
                raise ValueError("Block 9 QKVZ changed the selected incoming state")
        out = out_weight(checkpoint, rank, layer=9, projection="linear_attn.out_proj")
        cases[0]["gdn9_corrected_output_comparisons"] = compare_projection(
            observer, rank, placements, "out", out, family="gdn9", first_position=46,
        )
    return report


def grade_block10_qkvz(root, control, stock, previous, checkpoint, output_plan=None, *, layer=10):
    """Verify paired GDN applications before assessing the corrected output inputs."""
    from assess_heldout_blocks9_to12 import assess_block9_writer_shared_application, grade_lineage
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_writer_projection_pair import grade_projections

    if layer == 14:
        report = grade_block13_output(root, control, stock, previous, checkpoint)
    elif layer == 13:
        report = grade_block12_hc(root, control, stock, previous, checkpoint)
    else:
        report = assess_block9_writer_shared_application(root, control, stock)
    observer, frozen = (run / "panel-1/observer" for run in (root, previous))
    layouts, _ = assessed_placements(observer)
    prior, _ = assessed_placements(frozen)
    for rank, cases in report["ranks"].items():
        weight_hash = digest(checkpoint_weight(checkpoint, rank, layer))
        reader = read(observer / f"block{layer}-qkvz-rank{rank}.manifest")
        writer = None if (layer, rank) == (14, 1) else read(observer / f"writer-gdn{layer}-rank{rank}.manifest")
        if reader["weight_sha256"] != weight_hash or (writer and writer["weight_sha256"] != weight_hash):
            raise ValueError(f"Block {layer} intervention changed checkpoint provenance")
        raw = (observer / f"block{layer}-qkvz-rank{rank}.raw").read_bytes()
        stride = 6144 * 2
        if len(raw) != 4 * stride or hashlib.sha256(raw).hexdigest() != reader["canonical_sha256"]:
            raise ValueError(f"Block {layer} reader payload failed authentication")
        hashes = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        lineage_baseline = {}
        writer_arms = writer["arms"] if writer else [None] * len(layouts)
        for layout, old_layout, writer_arm, case in zip(layouts, prior, writer_arms, cases, strict=True):
            step, slot, rows = layout
            old_step, old_slot, old_rows = old_layout
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError(f"Block {layer} correction changed the admitted placement")
            _, live = capture(observer, rank, *layout, weight_hash, family=f"gdn{layer}", kind="qkvz")
            _, old = capture(frozen, rank, *old_layout, weight_hash, family=f"gdn{layer}", kind="qkvz")
            if any(digest(live[key]) != digest(old[key]) for key in ("input", "stock")):
                raise ValueError(f"Block {layer} correction changed a frozen reader projection operand")
            reader_receipt = read(observer / f"dictionary-gdn{layer}-qkvz-apply-rank-{rank}-step-{step:03}.json")
            writer_receipt = observer / f"writer-gdn{layer}-apply-rank-{rank}-step-{step-1:03}.json"
            if writer:
                if read(writer_receipt) != dict(rank=rank, step=step-1, slot=slot, peers_exact=True,
                                                positions=writer["positions"], reference_step=writer_arm["step"],
                                                canonical_sha256=writer["canonical_sha256"]):
                    raise ValueError(f"Block {layer} writer application differs from the plan")
            elif writer_receipt.exists():
                raise ValueError(f"Block {layer} writer application reached the protected rank")
            if (reader_receipt != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                       canonical_sha256=reader["canonical_sha256"], stock_sha256=digest(live["stock"]))
                    or fingerprint(observer, rank, step, slot, f"successor.layer{layer}.qkvz_effective") != hashes):
                raise ValueError(f"Block {layer} effective projection or application receipt differs from the plan")
            case[f"block{layer}_qkvz_certified"] = True
            if layer in (13, 14):
                case[f"block{layer}_lineage"] = grade_lineage(observer, rank, step, slot, layer, lineage_baseline)
                record = read(observer / f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json")
                solo_state = lineage_baseline.setdefault("reader", record)
                case[f"block{layer}_state_exact_to_solo"] = {
                    key: record[key] == solo_state[key] for key in ("history_sha256", "recurrent_sha256")
                }
        out = out_weight(checkpoint, rank, layer=layer, projection="linear_attn.out_proj")
        cases[0][f"block{layer}_corrected_reader_output"] = compare_projection(
            observer, rank, layouts, "out", out, family=f"gdn{layer}", first_position=46,
        )
    descriptor = (layer, f"writer-gdn{layer}-out", "out", 2048, f"gdn{layer}.projection_input", f"gdn{layer}.out_local", None)
    report["corrected_writer_output" if layer == 10 else f"block{layer}_corrected_writer_output"] = grade_projections(
        observer, layouts, checkpoint, (descriptor,), plan_dir=output_plan,
    )
    return report


def grade_block10_output(root, control, stock, predecessor, checkpoint):
    """Verify the output interventions and separate writer and reader propagation."""
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_writer_projection_pair import boundary

    report = grade_block10_qkvz(root, control, stock, predecessor, checkpoint)
    observer = root / "panel-1/observer"
    layouts, _ = assessed_placements(observer)
    solo_step, solo_slot, _ = layouts[0]
    for rank, cases in report["ranks"].items():
        prefix = observer / f"block10-out-rank{rank}"
        reader = read(prefix.with_suffix(".manifest"))
        raw = prefix.with_suffix(".raw").read_bytes()
        stride = 2048 * 2
        if len(raw) != stride * 4 or hashlib.sha256(raw).hexdigest() != reader["canonical_sha256"]:
            raise ValueError("Block 10 reader output reference failed authentication")
        expected = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        writer_prefix = observer / "writer-gdn10-out-rank1"
        writer = read(writer_prefix.with_suffix(".manifest"))
        writer_raw = writer_prefix.with_suffix(".raw").read_bytes()
        if len(writer_raw) != stride * 2 or hashlib.sha256(writer_raw).hexdigest() != writer["canonical_sha256"]:
            raise ValueError("Block 10 writer output reference failed authentication")
        writer_expected = [hashlib.sha256(writer_raw[i:i + stride]).hexdigest()
                           for i in range(0, len(writer_raw), stride)]
        sites = ("gdn10.out_effective", "gdn10.out_reduced", "writer.exit.10.block",
                 "layer11.attention_input", "writer.exit.11.block",
                 "layer12.attention_input", "gdn12.qkv", "writer.exit.12.block")
        writer_solo = {site: boundary(observer, rank, solo_step-1, solo_slot, site) for site in sites}
        for (step, slot, rows), arm, case in zip(layouts, writer["arms"], cases, strict=True):
            receipt = read(observer / f"dictionary-gdn10-out-apply-rank-{rank}-step-{step:03}.json")
            if (receipt != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                canonical_sha256=reader["canonical_sha256"],
                                stock_sha256=receipt["stock_sha256"])
                    or dict(slot=slot, rows=rows, stock_sha256=receipt["stock_sha256"]) not in reader["arms"]
                    or fingerprint(observer, rank, step, slot, "gdn10.out_effective") != expected):
                raise ValueError("Block 10 reader output failed exact payload or placement checks")
            writer_receipt = observer / f"writer-gdn10-out-apply-rank-{rank}-step-{step-1:03}.json"
            effective = boundary(observer, rank, step-1, slot, "gdn10.out_effective")
            if rank == 1:
                if (read(writer_receipt) != dict(rank=1, step=step-1, slot=slot, positions=[44, 45],
                                                peers_exact=True, reference_step=arm["step"],
                                                canonical_sha256=writer["canonical_sha256"])
                        or effective != writer_expected):
                    raise ValueError("Block 10 writer output failed exact payload or placement checks")
            elif writer_receipt.exists() or effective != boundary(observer, rank, step-1, slot, "gdn10.out_local"):
                raise ValueError("Block 10 writer output correction reached the protected rank")
            case["block10_output_certified"] = True
            case["writer_output_after_block10"] = {
                site: [44+i for i, (a, b) in enumerate(zip(
                    hashes, boundary(observer, rank, step-1, slot, site), strict=True)) if a != b]
                for site, hashes in writer_solo.items()
            }
    return report


def grade_block12_output(root, control, stock, predecessor, checkpoint):
    """Verify reader output correction and localize the remaining MLP discrepancy."""
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements

    report = grade_block10_qkvz(root, control, stock, predecessor, checkpoint, layer=12)
    observer = root / "panel-1/observer"
    layouts, _ = assessed_placements(observer)
    solo_step, solo_slot, _ = layouts[0]
    sites = (
        "gdn12.out_effective", "gdn12.out_reduced", "mlp_hc12.norm", "mlp_hc12.down_packed",
        "mlp_hc12.silu", "mlp_hc12.up", "layer12.mlp_input", "mlp12.router",
        "mlp12.gate-up.input", "mlp12.gate-up.output", "mlp12.down.input", "mlp12.down.output",
        "mlp12.gate.output", "mlp12.shared", "mlp12.experts", "layer12.mlp_result",
        "exit.12.block", "exit.13.block",
    )
    for rank, cases in report["ranks"].items():
        prefix = observer / f"block12-out-rank{rank}"
        manifest = prefix.with_suffix(".manifest").read_bytes()
        plan = json.loads(manifest)
        raw = prefix.with_suffix(".raw").read_bytes()
        stride = 2048 * 2
        if (hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text()
                or len(raw) != 4 * stride or hashlib.sha256(raw).hexdigest() != plan["canonical_sha256"]):
            raise ValueError("Block 12 output payload failed authentication")
        expected = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        weight = out_weight(checkpoint, rank, layer=12, projection="linear_attn.out_proj")
        weight_hash = digest(weight)
        if weight_hash != plan["weight_sha256"]:
            raise ValueError("Block 12 output weight differs from the certified shard")
        solo = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in sites}
        for layout, case in zip(layouts, cases, strict=True):
            step, slot, rows = layout
            _, frame = capture(observer, rank, *layout, weight_hash, family="gdn12", kind="out")
            arm = dict(slot=slot, rows=rows, stock_sha256=digest(frame["stock"]))
            if (arm not in plan["arms"] or digest(frame["input"]) != plan["input_sha256"]
                    or read(observer / f"dictionary-gdn12-out-apply-rank-{rank}-step-{step:03}.json")
                    != dict(rank=rank, step=step, canonical_sha256=plan["canonical_sha256"], peers_exact=True, **arm)
                    or fingerprint(observer, rank, step, slot, "gdn12.out_effective") != expected):
                raise ValueError("Block 12 output application left the sealed projection")
            case["block12_output_certified"] = True
            case["block12_mlp_frontier"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(
                    hashes, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site, hashes in solo.items()
            }
    return report


def grade_block12_hc(root, control, stock, predecessor, checkpoint):
    """Verify the focal HC down replay and find the next divergent block exit."""
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from replay_qwen4_hc_projection import load_weight

    report = grade_block12_output(root, control, stock, predecessor, checkpoint)
    observer, frozen = (run / "panel-1/observer" for run in (root, predecessor))
    layouts, _ = assessed_placements(observer)
    prior, _ = assessed_placements(frozen)
    weight, _ = load_weight(checkpoint, layer=12, branch="mlp")
    weight_hash = digest(weight)
    solo_step, solo_slot, _ = layouts[0]
    for rank, cases in report["ranks"].items():
        prefix = observer / f"block12-hc-down-rank{rank}"
        manifest = prefix.with_suffix(".manifest").read_bytes()
        plan = json.loads(manifest)
        raw = prefix.with_suffix(".raw").read_bytes()
        stride = 272 * 2
        if (hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text()
                or plan["weight_sha256"] != weight_hash
                or len(raw) != 4 * stride or hashlib.sha256(raw).hexdigest() != plan["canonical_sha256"]):
            raise ValueError("Block 12 HC plan differs from the checkpoint-backed reference")
        expected = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        for layout, old_layout, case in zip(layouts, prior, cases, strict=True):
            step, slot, rows = layout
            old_step, old_slot, old_rows = old_layout
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("Block 12 HC correction changed placement")
            for site in ("mlp_hc12.norm", "mlp_hc12.down_packed", "gdn12.out_reduced"):
                if fingerprint(observer, rank, step, slot, site) != fingerprint(
                        frozen, rank, old_step, old_slot, site):
                    raise ValueError(f"Block 12 HC correction changed frozen {site}")
            _, frame = capture(observer, rank, *layout, weight_hash, family="hc12", kind="down")
            arm = dict(slot=slot, rows=rows, stock_sha256=digest(frame["stock"]))
            receipt = read(observer / f"dictionary-gdn12-hc-down-apply-rank-{rank}-step-{step:03}.json")
            if (arm not in plan["arms"] or digest(frame["input"]) != plan["input_sha256"]
                    or receipt != dict(rank=rank, step=step, canonical_sha256=plan["canonical_sha256"], peers_exact=True, **arm)
                    or fingerprint(observer, rank, step, slot, "mlp_hc12.down_effective") != expected):
                raise ValueError("Block 12 HC position-48 correction failed authentication")
            case["block12_hc_certified"] = True
            case["after_block12_different_exits"] = {
                layer: [46+i for i, (a, b) in enumerate(zip(
                    fingerprint(observer, rank, solo_step, solo_slot, f"exit.{layer:02d}.block"),
                    fingerprint(observer, rank, step, slot, f"exit.{layer:02d}.block"), strict=True)) if a != b]
                for layer in range(12, 40)
            }
    return report


def grade_block13_output(root, control, stock, predecessor, checkpoint):
    """Verify both output references and trace their downstream consumers."""
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_dictionary_ple_candidate import assessed_placements
    from assess_writer_projection_pair import boundary

    report = grade_block10_qkvz(root, control, stock, predecessor, checkpoint, layer=13)
    observer = root / "panel-1/observer"
    layouts, _ = assessed_placements(observer)
    solo_step, solo_slot, _ = layouts[0]
    writer_prefix = observer / "writer-gdn13-out-rank0"
    writer = read(writer_prefix.with_suffix(".manifest"))
    writer_raw = writer_prefix.with_suffix(".raw").read_bytes()
    stride = 2048 * 2
    if (writer["positions"] != [44, 45] or len(writer_raw) != stride * 2
            or hashlib.sha256(writer_raw).hexdigest() != writer["canonical_sha256"]):
        raise ValueError("Block 13 writer output payload failed authentication")
    writer_expected = [hashlib.sha256(writer_raw[i:i + stride]).hexdigest()
                       for i in range(0, len(writer_raw), stride)]
    reader_sites = (
        "gdn13.out_effective", "gdn13.out_reduced", "mlp_hc13.norm", "mlp_hc13.down_packed",
        "mlp_hc13.silu", "mlp_hc13.up", "layer13.mlp_input", "mlp13.router", "mlp13.gate-up.input",
        "mlp13.gate-up.output", "mlp13.down.input", "mlp13.down.output", "mlp13.shared",
        "mlp13.experts", "layer13.mlp_result", "exit.13.block", "layer14.attention_input",
        "gdn14.qkv", "gdn14.conv", "gdn14.recurrent", "exit.14.block",
    )
    writer_sites = ("gdn13.out_effective", "gdn13.out_reduced", "writer.exit.13.block",
                    "layer14.attention_input", "writer.exit.14.block")
    for rank, cases in report["ranks"].items():
        prefix = observer / f"block13-out-rank{rank}"
        reader = read(prefix.with_suffix(".manifest"))
        raw = prefix.with_suffix(".raw").read_bytes()
        if len(raw) != stride * 4 or hashlib.sha256(raw).hexdigest() != reader["canonical_sha256"]:
            raise ValueError("Block 13 reader output payload failed authentication")
        expected = [hashlib.sha256(raw[i:i + stride]).hexdigest() for i in range(0, len(raw), stride)]
        solo = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in reader_sites}
        writer_solo = {site: boundary(observer, rank, solo_step-1, solo_slot, site) for site in writer_sites}
        for (step, slot, rows), arm, case in zip(layouts, writer["arms"], cases, strict=True):
            effective = boundary(observer, rank, step-1, slot, "gdn13.out_effective")
            writer_receipt = observer / f"writer-gdn13-out-apply-rank-{rank}-step-{step-1:03}.json"
            if rank == 0:
                if (read(writer_receipt) != dict(rank=0, step=step-1, slot=slot, positions=[44, 45],
                                                peers_exact=True, reference_step=arm["step"],
                                                canonical_sha256=writer["canonical_sha256"])
                        or effective != writer_expected):
                    raise ValueError("Block 13 writer output did not match the certified rows")
            elif writer_receipt.exists() or effective != boundary(observer, rank, step-1, slot, "gdn13.out_local"):
                raise ValueError("Block 13 writer correction reached the protected rank")
            receipt = read(observer / f"dictionary-gdn13-out-apply-rank-{rank}-step-{step:03}.json")
            if (receipt != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                canonical_sha256=reader["canonical_sha256"], stock_sha256=receipt["stock_sha256"])
                    or dict(slot=slot, rows=rows, stock_sha256=receipt["stock_sha256"]) not in reader["arms"]
                    or fingerprint(observer, rank, step, slot, "gdn13.out_effective") != expected):
                raise ValueError("Block 13 reader output did not match the certified rows")
            case["block13_output_certified"] = True
            case["block13_output_frontier"] = {
                site: [46+i for i,(a,b) in enumerate(zip(
                    hashes, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                for site, hashes in solo.items()
            }
            case["block13_writer_frontier"] = {
                site: [44+i for i,(a,b) in enumerate(zip(
                    hashes, boundary(observer, rank, step-1, slot, site), strict=True)) if a != b]
                for site, hashes in writer_solo.items()
            }
    return report


def assess(root, stock, previous, model):
    current = assess_predecessor(root, stock)
    baseline = assess_predecessor(previous, stock)
    observer = root / "panel-1/observer"
    reports = {}
    for rank in (0, 1):
        now, old = [report["ranks"][rank] for report in (current, baseline)]
        if now["comparisons"] != old["comparisons"]:
            raise ValueError("GDN tap changed the guarded QSA predecessor result")
        layouts = [(c["step"], c["slot"], c["rows"]) for c in now["receipts"]]
        solo = boundaries(observer, rank, *layouts[0][:2])
        differences = []
        for step, slot, rows in layouts[1:]:
            other = boundaries(observer, rank, step, slot)
            if other.keys() != solo.keys():
                raise ValueError("GDN trace site coverage differs")
            changed = {key: [45 + i for i, (a, b) in enumerate(zip(values, other[key], strict=True)) if a != b]
                       for key, values in solo.items() if values != other[key]}
            differences.append(dict(step=step, slot=slot, rows=rows, changed=changed))
        weights = dict(qkvz=checkpoint_weight(model, rank, layer=8),
                       out=out_weight(model, rank, layer=8, projection="linear_attn.out_proj"))
        reports[rank] = dict(
            boundary_differences=differences,
            projections={key: compare_projection(observer, rank, layouts, key, weight)
                         for key, weight in weights.items()},
        )
    return dict(ranks=reports, restored_stream=current["restored_stream"])


def grade_candidate(root, stock, previous, model):
    report = assess_predecessor(root, stock)
    baseline = assess_predecessor(previous, stock)
    observer = root / "panel-1/observer"
    for rank in (0, 1):
        current = report["ranks"][rank]
        old = baseline["ranks"][rank]
        if [r["output_sha256"] for r in current["receipts"]] != [r["output_sha256"] for r in old["receipts"]]:
            raise ValueError("the GDN8 intervention changed the certified QSA7 output")
        cases = []
        for item in current["receipts"]:
            step, slot, rows = (item[key] for key in ("step", "slot", "rows"))
            sites = boundaries(observer, rank, step, slot)
            weights = dict(qkvz=checkpoint_weight(model, rank, layer=8),
                           out=out_weight(model, rank, layer=8, projection="linear_attn.out_proj"))
            projections = {}
            for kind, weight in weights.items():
                receipt = read(observer / f"heldout-gdn8-{kind}-apply-rank-{rank}-step-{step:03}.json")
                if ((receipt["rank"], receipt["step"], receipt["slot"], receipt["rows"])
                        != (rank, step, slot, rows) or not receipt["peers_exact"]):
                    raise ValueError("held-out GDN8 intervention lost its geometry or changed a peer")
                _, frame = capture(observer, rank, step, slot, rows, digest(weight), family="gdn8", kind=kind)
                activation = frame["input"].view(torch.uint16).numpy()
                tiles = list(certified_tiles(activation, weight.view(torch.uint16).numpy()))
                exact = np.concatenate([part for _, part, _ in tiles])
                exact_hash = hashlib.sha256(exact.tobytes()).hexdigest()
                if receipt["output_sha256"] != exact_hash:
                    raise ValueError(f"held-out GDN8 {kind} disagrees with independent arithmetic")
                projections[kind] = dict(receipt, input_sha256=digest(frame["input"]),
                                         certified_words=exact.size)
            cases.append((sites, dict(step=step, rows=rows, slot=slot, projections=projections)))
        solo = cases[0][0]
        current["gdn8"] = []
        for sites, result in cases:
            if sites.keys() != solo.keys():
                raise ValueError("held-out GDN8 candidate boundary coverage changed")
            result["differing_boundaries"] = {
                key: [45 + i for i, (a, b) in enumerate(zip(values, sites[key], strict=True)) if a != b]
                for key, values in solo.items() if values != sites[key]
            }
            current["gdn8"].append(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "previous", "model"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    grade = grade_candidate if args.candidate else assess
    print(json.dumps(grade(args.root, args.stock, args.previous, args.model), indent=2))

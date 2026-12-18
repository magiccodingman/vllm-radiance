"""Verify the single-row position-56 Block 2 projection intervention."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_gdn29_packed_reference import PARTS
from assess_verifier_emissions import assess as read_emissions, read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def assess(solo, mixed, frozen_solo, frozen_mixed, checkpoint, frozen_receipt):
    panels = (solo, mixed)
    frozen = (frozen_solo, frozen_mixed)
    weight = checkpoint_weight(checkpoint, 0, layer=2)
    captured = []
    for panel, original in zip(panels, frozen, strict=True):
        for name in ("off-before.json", "off-before-positions.json", "off-after.json", "off-after-positions.json"):
            if (panel / name).read_bytes() != (original / name).read_bytes():
                raise ValueError(f"causal replay changed the observer-off control in {panel}")
        obs = panel / "observer"
        guard = read(obs / "next-wire-gdn2-causal.config")
        old_state = read(original / "observer/next-wire-gdn2-rank-0.json")
        receipt = read(obs / "next-wire-gdn2-causal-rank-0.json")
        frame = torch.load(BytesIO(private_bytes(obs / "next-wire-gdn2-causal-rank-0.pt", 64 * 1024)),
                           map_location="cpu", weights_only=True)
        for name, shape in (("inputs", (1, 2048)), ("stock", (1, 6144)), ("exact", (1, 6144))):
            value = frame[name]
            if value.shape != shape or value.dtype != torch.bfloat16:
                raise ValueError("unexpected captured QKVZ descriptor")
        if (receipt["position"] != 56 or receipt["rank"] != 0 or receipt["step"] != guard["step"]
                or receipt["slot"] != guard["slot"] or not receipt["preserved_other_rows_and_z"]
                or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2
                or sha(frame["inputs"]) != guard["input_sha256"] or sha(weight) != guard["weight_sha256"]
                or sha(frame["stock"]) != old_state["stages"]["projection"]["qkvz"]
                or receipt["weight_sha256"] != guard["weight_sha256"]):
            raise ValueError("QKVZ witness, checkpoint, or preservation failure")
        captured.append((frame, receipt))
    if differing(captured[0][0]["inputs"], captured[1][0]["inputs"]):
        raise ValueError("paired projection inputs do not match")
    reference, accounting = certify_tiled_fp64_bf16_projection(captured[0][0]["inputs"], weight)
    comparisons = []
    for frame, receipt in captured:
        if differing(reference, frame["exact"]):
            raise ValueError("live projection did not match the independent CPU arithmetic")
        corrected = frame["stock"].clone()
        corrected[:, PARTS["qkv"]] = reference[:, PARTS["qkv"]]
        if sha(corrected) != receipt["effective_sha256"]:
            raise ValueError("effective packed result differs from certified QKV plus stock Z")
        comparisons.append({part: differing(frame["stock"][:, section], reference[:, section])
                            for part, section in PARTS.items()})
    diagnostics = {}
    for arm, panel, original, wave in zip(("solo", "mixed"), panels, frozen, ("solo_before", "paired_first"), strict=True):
        actual = read_emissions(panel, prefix_arm=arm, successor=True, next_wire=True)
        expected = read_emissions(original, prefix_arm=arm, successor=True, next_wire=True)
        if [frame for frame in actual["frames"] if frame["query_positions"][0] != 56] != [
            frame for frame in expected["frames"] if frame["query_positions"][0] != 56
        ]:
            raise ValueError(f"causal replay changed the corrected predecessor packets in {arm}")
        focal = [frame for frame in actual["frames"] if frame["query_positions"][0] == 56]
        if len(focal) != 2 or focal[0]["score_hashes"] != focal[1]["score_hashes"]:
            raise ValueError(f"TP ranks disagree on causal verifier output in {arm}")
        wire = read(panel / "on-positions.json")[wave]
        original_wire = read(original / "on-positions.json")[wave]
        prefix = [row for row in wire["transaction-retry"] if row["query_position"] < 56]
        if prefix != [row for row in original_wire["transaction-retry"] if row["query_position"] < 56]:
            raise ValueError(f"causal replay changed the wire before position 56 in {arm}")
        diagnostics[arm] = dict(first_query_hashes=focal[0]["first_query_hashes"],
                                score_hashes=focal[0]["score_hashes"], emission_count=focal[0]["emitted_count"],
                                csharp_peer_wire_exact=wire["csharp-first-duplicate"] == original_wire["csharp-first-duplicate"],
                                focal_wire=next(row for row in wire["transaction-retry"] if row["query_position"] == 56))
    states = []
    block_exits = {}
    for rank in (0, 1):
        pair = [read(panel / "observer" / f"next-wire-gdn2-rank-{rank}.json") for panel in panels]
        old = [read(panel / "observer" / f"next-wire-gdn2-rank-{rank}.json") for panel in frozen]
        for current, previous in zip(pair, old, strict=True):
            for key in ("state", "projection"):
                if current["stages"][key] != previous["stages"][key]:
                    raise ValueError(f"causal replay changed Block 2 stock {key} on rank {rank}")
            if current["accepted"] != previous["accepted"]:
                raise ValueError("accepted-history length changed")
            if rank == 1 and current["stages"] != previous["stages"]:
                raise ValueError("rank-one local GDN arithmetic changed")
        states.append({site: sorted(name for name in fields if fields[name] != pair[1]["stages"][site][name])
                       for site, fields in pair[0]["stages"].items()})
        current_layers = [read(panel / "observer" / f"next-wire-decoder-rank-{rank}.json")["layers"]
                          for panel in panels]
        old_layers = [read(panel / "observer" / f"next-wire-decoder-rank-{rank}.json")["layers"]
                      for panel in frozen]
        if any(now.get(str(layer)) != before.get(str(layer))
               for now, before in zip(current_layers, old_layers, strict=True) for layer in (0, 1)):
            raise ValueError(f"causal replay changed a decoder exit before Block 2 on rank {rank}")
        expected_layers = {str(layer) for layer in range(40)}
        if any(set(layers) != expected_layers for layers in current_layers):
            raise ValueError(f"causal decoder census incomplete on rank {rank}")
        block_exits[rank] = next((layer for layer in range(40)
                                  if current_layers[0][str(layer)] != current_layers[1][str(layer)]), None)
    return dict(solo=solo.parent.name, mixed=mixed.parent.name,
                certified_words=sum(row["words"] for row in accounting),
                reference_sha256=sha(reference), stock_differences_vs_reference=comparisons,
                rank_differences_after_intervention=states, first_unequal_exit=block_exits,
                diagnostics=diagnostics,
                historical_first_wire_difference=read(frozen_receipt)["first_divergent_wire"]["position"])


def assess_block14(solo, mixed, causal, baseline, *, native=False):
    # Ignore only the run directory identities when comparing the causal
    # receipt. The intervention, full raw-score hashes and wire are frozen.
    causal_fields = {k: v for k, v in causal.items() if k not in {"solo", "mixed"}}
    baseline_fields = {k: v for k, v in baseline.items() if k not in {"solo", "mixed"}}
    if causal_fields != baseline_fields or causal["first_unequal_exit"] != {0: 14, 1: 14}:
        raise ValueError("Block 14 trace changed the frozen causal witness")
    sites = ("post_ple", "attention_residual", "attention_input", "attention_injection",
             "attention_result", "mlp_residual", "mlp_input", "mlp_injection")
    ranks = {}
    for rank in (0, 1):
        rows = []
        for panel in (solo, mixed):
            observer = panel / "observer"
            row = read(observer / f"next-wire-block14-rank-{rank}.json")
            native = read(observer / f"next-wire-gdn2-rank-{rank}.json")
            if (row["rank"] != rank or row["step"] != native["step"]
                    or set(row["boundaries"]) != set(sites)
                    or any(not isinstance(digest, str) or len(digest) != 64
                           for digest in row["boundaries"].values())):
                raise ValueError("incomplete or misattributed Block 14 boundary receipt")
            rows.append(row["boundaries"])
        differing_sites = [site for site in sites if rows[0][site] != rows[1][site]]
        ranks[rank] = dict(first_unequal_boundary=differing_sites[0] if differing_sites else None,
                           differing_boundaries=differing_sites, solo=rows[0], mixed=rows[1])
    report = dict(causal=causal, frozen_causal_exact=True, block14=ranks)
    if native:
        native_ranks = {}
        stages = ("projection", "state", "core_input", "post_conv", "core_output")
        for rank in (0, 1):
            frames = []
            for panel in (solo, mixed):
                observer = panel / "observer"
                frame = read(observer / f"next-wire-gdn14-rank-{rank}.json")
                boundary = read(observer / f"next-wire-block14-rank-{rank}.json")
                if (frame["rank"] != rank or frame["step"] != boundary["step"]
                        or set(frame["stages"]) != set(stages)):
                    raise ValueError("incomplete or misattributed native Block 14 receipt")
                frames.append(frame)
            before, after = (frame["stages"] for frame in frames)
            differences = {}
            for stage in stages:
                if before[stage].keys() != after[stage].keys():
                    raise ValueError("Block 14 operand inventory differs across arms")
                differences[stage] = sorted(
                    key for key, digest in before[stage].items() if digest != after[stage][key]
                )
            native_ranks[rank] = dict(accepted=[frame["accepted"] for frame in frames],
                                      differences=differences, solo=frames[0], mixed=frames[1])
        report["native_gdn14"] = native_ranks
    return report


def assess_gdn14_causal(solo, mixed, checkpoint, causal, baseline, *, block=14):
    for field in ("certified_words", "reference_sha256", "stock_differences_vs_reference",
                  "rank_differences_after_intervention"):
        if causal[field] != baseline["causal"][field]:
            raise ValueError(f"Block 14 replay changed the Block 2 receipt field {field}")
    ranks = certify_gdn_sections(solo, mixed, checkpoint, baseline[f"native_gdn{block}"], block=block)
    return {"causal": causal, f"certified_gdn{block}": ranks}


def certify_gdn_sections(solo, mixed, checkpoint, baseline, *, block):
    ranks = {}
    for rank in (0, 1):
        section = "z" if (block, rank) in {(14, 1), (20, 0)} else "qkv"
        weight = checkpoint_weight(checkpoint, rank, layer=block)
        witnesses = []
        for arm, panel in (("solo", solo), ("mixed", mixed)):
            root = panel / "observer"
            stem = f"next-wire-gdn{block}-causal-rank-{rank}"
            guard = read(root / f"{stem}.config")
            receipt = read(root / f"{stem}.json")
            frame = torch.load(BytesIO(private_bytes(root / f"{stem}.pt", 64 * 1024)),
                               map_location="cpu", weights_only=True)
            if any(frame[key].shape != shape or frame[key].dtype != torch.bfloat16
                   for key, shape in (("inputs", (1, 2048)), ("stock", (1, 6144)), ("exact", (1, 6144)))):
                raise ValueError(f"unexpected Block {block} focal descriptor")
            if (receipt["rank"] != rank or receipt["position"] != 56 or receipt["section"] != section
                    or receipt["step"] != guard["step"] or receipt["slot"] != guard["slot"]
                    or not receipt["preserved_other_rows_and_section"]
                    or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2
                    or sha(weight) != guard["weight_sha256"] or sha(frame["inputs"]) != guard["input_sha256"]
                    or receipt["weight_sha256"] != guard["weight_sha256"]
                    or sha(frame["stock"]) != guard["stock_sha256"]):
                raise ValueError(f"Block {block} checkpoint or replay guard failed")
            native = read(root / f"next-wire-gdn{block}-rank-{rank}.json")
            old = baseline[str(rank)][arm]
            for field in ("projection", "state"):
                if native["stages"][field] != old["stages"][field]:
                    raise ValueError(f"Block {block} stock {field} changed on rank {rank}")
            if native["accepted"] != old["accepted"]:
                raise ValueError(f"Block {block} accepted history changed")
            reference, _ = certify_tiled_fp64_bf16_projection(frame["inputs"], weight)
            effective = frame["stock"].clone()
            effective[:, PARTS[section]] = reference[:, PARTS[section]]
            if differing(reference, frame["exact"]) or sha(effective) != receipt["effective_sha256"]:
                raise ValueError(f"Block {block} live projection failed independent CPU certification")
            witnesses.append(dict(input_sha256=sha(frame["inputs"]), effective_sha256=sha(effective),
                                  stock_differences={k: differing(frame["stock"][:, sl], reference[:, sl])
                                                     for k, sl in PARTS.items()}))
        if witnesses[0]["input_sha256"] != witnesses[1]["input_sha256"]:
            raise ValueError(f"paired Block {block} replay inputs differ")
        ranks[rank] = dict(section=section, effective_exact=(
            witnesses[0]["effective_sha256"] == witnesses[1]["effective_sha256"]),
            solo=witnesses[0], mixed=witnesses[1])
    return ranks


def assess_block18(solo, mixed, report, baseline, *, native=False):
    keys = {"solo", "mixed"}
    if (report["certified_gdn14"] != baseline["certified_gdn14"]
            or {k: v for k, v in report["causal"].items() if k not in keys}
            != {k: v for k, v in baseline["causal"].items() if k not in keys}
            or report["causal"]["first_unequal_exit"] != {0: 18, 1: 18}):
        raise ValueError("Block 18 trace changed the combined causal witness")
    sites = ("post_ple", "attention_residual", "attention_input", "attention_injection",
             "attention_result", "mlp_residual", "mlp_input", "mlp_injection")
    ranks = {}
    for rank in (0, 1):
        boundaries = []
        for panel in (solo, mixed):
            observer = panel / "observer"
            row = read(observer / f"next-wire-block18-rank-{rank}.json")
            native = read(observer / f"next-wire-gdn14-rank-{rank}.json")
            if row["rank"] != rank or row["step"] != native["step"] or set(row["boundaries"]) != set(sites):
                raise ValueError("incomplete or misattributed Block 18 boundary receipt")
            boundaries.append(row["boundaries"])
        differences = [site for site in sites if boundaries[0][site] != boundaries[1][site]]
        ranks[rank] = dict(first_unequal_boundary=next(iter(differences), None),
                           differences=differences, solo=boundaries[0], mixed=boundaries[1])
    result = dict(combined=report, frozen_combined_exact=True, block18=ranks)
    if native:
        cells = {}
        for rank in (0, 1):
            frames = []
            for panel in (solo, mixed):
                observer = panel / "observer"
                frame = read(observer / f"next-wire-gdn18-rank-{rank}.json")
                boundary = read(observer / f"next-wire-block18-rank-{rank}.json")
                if frame["rank"] != rank or frame["step"] != boundary["step"]:
                    raise ValueError("misattributed native Block 18 receipt")
                frames.append(frame)
            left, right = (frame["stages"] for frame in frames)
            expected = {"projection", "state", "core_input", "post_conv", "core_output"}
            if set(left) != expected or set(right) != expected:
                raise ValueError("incomplete native Block 18 stages")
            differences = {}
            for site, fields in left.items():
                if fields.keys() != right[site].keys():
                    raise ValueError("native Block 18 operand inventory differs")
                differences[site] = sorted(k for k, digest in fields.items() if digest != right[site][k])
            cells[rank] = dict(differences=differences, solo=frames[0], mixed=frames[1])
        result["native_gdn18"] = cells
    return result


def assess_gdn18_output(solo, mixed, checkpoint, report, baseline, *, block=18, selected_rank=None):
    from safetensors import safe_open

    if selected_rank is None:
        selected_rank = {18: 1, 20: 0, 25: 1}[block]
    key = f"model.language_model.layers.{block}.linear_attn.out_proj.weight"
    shard_name = read(checkpoint / "model.safetensors.index.json")["weight_map"][key]
    with safe_open(checkpoint / shard_name, framework="pt", device="cpu") as shard:
        source = shard.get_tensor(key)
    if source.dtype != torch.bfloat16 or source.shape != (2048, 4096):
        raise ValueError("unexpected GDN output checkpoint descriptor")
    weight = source[:, selected_rank * 2048:(selected_rank + 1) * 2048].contiguous()
    previous_sections = {18: ("certified_gdn14", "certified_gdn18"), 20: ("certified_gdn20",), 25: (), 29: ()}
    for name in previous_sections[block]:
        if report[name] != {int(k): v for k, v in baseline[name].items()}:
            raise ValueError(f"output replay changed {name}")
    frames = {}
    for arm, panel in (("solo", solo), ("mixed", mixed)):
        root = panel / "observer"
        stem = f"next-wire-gdn{block}-causal-out-rank-{selected_rank}"
        guard = read(root / f"{stem}.config")
        receipt = read(root / f"{stem}.json")
        frame = torch.load(BytesIO(private_bytes(root / f"{stem}.pt", 64 * 1024)),
                           map_location="cpu", weights_only=True)
        if any(value.shape != (1, 2048) or value.dtype != torch.bfloat16 for value in frame.values()):
            raise ValueError("unexpected GDN output witness descriptor")
        if (receipt["rank"] != selected_rank or receipt["position"] != 56 or receipt["section"] != "out"
                or receipt["step"] != guard["step"] or receipt["slot"] != guard["slot"]
                or not receipt["preserved_other_rows_and_section"]
                or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2
                or sha(weight) != guard["weight_sha256"] or sha(frame["inputs"]) != guard["input_sha256"]
                or receipt["weight_sha256"] != guard["weight_sha256"]
                or sha(frame["stock"]) != guard["stock_sha256"]):
            raise ValueError("GDN output checkpoint or replay guard failed")
        old = {18: lambda: baseline["native"][arm],
               20: lambda: baseline["native_gdn20"][arm],
               25: lambda: baseline[arm],
               29: lambda: baseline[arm]}[block]()
        reduced = {}
        for rank in (0, 1):
            native = read(root / f"next-wire-gdn{block}-rank-{rank}.json")
            if ({k: v for k, v in native["stages"].items() if k != "attention_output"}
                    != {k: v for k, v in old[rank]["stages"].items() if k != "attention_output"}
                    or native["accepted"] != old[rank]["accepted"]):
                raise ValueError("GDN output replay changed a pre-reduction control")
            reduced[rank] = native["stages"]["attention_output"]["values"]
        reference, _ = certify_tiled_fp64_bf16_projection(frame["inputs"], weight)
        if differing(reference, frame["exact"]) or sha(reference) != receipt["effective_sha256"]:
            raise ValueError("GDN output failed independent CPU certification")
        frames[arm] = dict(input_sha256=sha(frame["inputs"]), effective_sha256=sha(reference),
                           stock_differences=differing(frame["stock"], reference), reduced=reduced)
    if frames["solo"]["input_sha256"] != frames["mixed"]["input_sha256"]:
        raise ValueError("paired GDN output replay inputs differ")
    report[f"certified_gdn{block}_output"] = frames
    return report


def assess_block29_output(solo, mixed, frozen_solo, frozen_mixed, checkpoint, baseline):
    panels = {"solo": solo, "mixed": mixed}
    controls = {"solo": frozen_solo, "mixed": frozen_mixed}
    report = {"ranks": {}, "arms": {}}
    for rank in (0, 1):
        cell = assess_gdn18_output(
            solo, mixed, checkpoint, {}, baseline, block=29, selected_rank=rank,
        )["certified_gdn29_output"]
        if cell["solo"]["effective_sha256"] != cell["mixed"]["effective_sha256"]:
            raise ValueError(f"Block 29 rank {rank} exact output differs across geometry")
        exits = {}
        for arm, panel in panels.items():
            control = controls[arm]
            observer = panel / "observer"
            previous = control / "observer"
            step = baseline[arm][rank]["step"]
            packet_name = f"packet-rank-{rank}-step-{step:03}.json"
            current_packet, frozen_packet = (read(path / packet_name) for path in (observer, previous))
            geometry = (
                "computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
                "input_hmac", "proposal_hmac", "seed_hmac", "positions", "proposed_drafts",
                "query_starts", "real_rows", "next_wire_slot",
            )
            if any(current_packet[field] != frozen_packet[field] for field in geometry):
                raise ValueError(f"Block 29 {arm} rank {rank} changed the frozen geometry")
            for path in previous.glob(f"next-wire-*-causal*-rank-{rank}.json"):
                if path.read_bytes() != (observer / path.name).read_bytes():
                    raise ValueError(f"earlier intervention changed: {path.name}")
            name = f"next-wire-decoder-rank-{rank}.json"
            exits[arm] = read(observer / name)["layers"]
            prior = read(previous / name)["layers"]
            if set(exits[arm]) != {str(layer) for layer in range(40)} or any(
                exits[arm][str(layer)] != prior[str(layer)] for layer in range(29)
            ):
                raise ValueError("Block 29 output changed an earlier decoder exit or coverage")
        report["ranks"][rank] = {
            "certification": cell,
            "first_unequal_exit": next(
                (layer for layer in range(40) if exits["solo"][str(layer)] != exits["mixed"][str(layer)]),
                None,
            ),
        }
    for arm, panel in panels.items():
        control = controls[arm]
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                name = wave + suffix
                if (panel / name).read_bytes() != (control / name).read_bytes():
                    raise ValueError(f"Block 29 output changed the {arm} {wave} wire")
        for earlier in ("panel-1", "panel-2"):
            for wave in ("on", "off-before", "off-after"):
                name = f"{earlier}/{wave}.json"
                if (panel.parent / name).read_bytes() != (control.parent / name).read_bytes():
                    raise ValueError(f"Block 29 output changed {arm} {name}")
        for name in ("done", "content_chunks", "finish_events"):
            if not read(panel.parent / "restored-stream.json")[name]:
                raise ValueError(f"Block 29 {arm} streaming was not restored")
        current, prior = (
            read_emissions(path, prefix_arm=arm, successor=True, next_wire=True)["frames"]
            for path in (panel, control)
        )
        if [row for row in current if row["query_positions"][0] != 56] != [
            row for row in prior if row["query_positions"][0] != 56
        ]:
            raise ValueError(f"Block 29 {arm} changed prior verifier packets")
        focal = [row for row in current if row["query_positions"][0] == 56]
        if len(focal) != 2 or focal[0]["score_hashes"] != focal[1]["score_hashes"]:
            raise ValueError(f"Block 29 {arm} rank-local verifier evidence disagrees")
        wave = "solo_before" if arm == "solo" else "paired_first"
        wire, old_wire = (read(path / "on-positions.json")[wave] for path in (panel, control))
        if (wire["csharp-first-duplicate"] != old_wire["csharp-first-duplicate"]
                or [row for row in wire["transaction-retry"] if row["query_position"] < 56]
                != [row for row in old_wire["transaction-retry"] if row["query_position"] < 56]):
            raise ValueError(f"Block 29 {arm} changed the frozen peer or focal prefix")
        report["arms"][arm] = {
            "first_query_hashes": focal[0]["first_query_hashes"],
            "focal_wire": next(row for row in wire["transaction-retry"] if row["query_position"] == 56),
        }
    return report


def assess_shared37_output(solo, mixed, frozen_solo, frozen_mixed, checkpoint):
    return assess_late_projection(solo, mixed, frozen_solo, frozen_mixed, checkpoint, block=37)


def assess_late_projection(solo, mixed, frozen_solo, frozen_mixed, checkpoint, *, block):
    if block == 37:
        from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_weight

        weight = shared_weight(checkpoint, 0, "gate-up", layer=37)
        stem, section, width = "next-wire-gdn37-causal-shared-rank-0", "shared", 512
    elif block == 38:
        weight = checkpoint_weight(checkpoint, 0, layer=38)
        stem, section, width = "next-wire-gdn38-causal-rank-0", "z", 6144
    else:
        raise ValueError("Unsupported late projection")
    report = {}
    geometry = (
        "computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
        "input_hmac", "proposal_hmac", "seed_hmac", "positions", "proposed_drafts",
        "query_starts", "real_rows", "next_wire_slot",
    )
    for arm, panel, control in (("solo", solo, frozen_solo), ("mixed", mixed, frozen_mixed)):
        observer, old_observer = panel / "observer", control / "observer"
        guard, receipt = (read(observer / f"{stem}.{ext}") for ext in ("config", "json"))
        frame = torch.load(BytesIO(private_bytes(observer / f"{stem}.pt", 64 * 1024)),
                           map_location="cpu", weights_only=True)
        if set(frame) != {"inputs", "stock", "exact"} or any(
            frame[name].shape != (1, width) or frame[name].dtype != torch.bfloat16
            for name, width in (("inputs", 2048), ("stock", width), ("exact", width))
        ):
            raise ValueError("Unexpected Block 37 shared projection frame")
        name = f"next-wire-block{block}-rank-0.json"
        old, actual = (read(path / name)["boundaries"] for path in (old_observer, observer))
        if block == 37:
            stable = ("shared_gate_up_input", "shared_gate_up_output", "shared_gate_input",
                      "shared_gate_output", "moe_input", "router_logits", "routed")
            input_hash, stock_hash = old["shared_gate_up_input"], old["shared_gate_up_output"]
        else:
            stable = ("post_ple", "attention_input", "attention_residual", "attention_injection")
            input_hash = old["attention_input"]
            native_name = "next-wire-gdn38-rank-0.json"
            before, after = (read(path / native_name) for path in (old_observer, observer))
            for field in ("projection", "state", "core_input", "post_conv", "core_output"):
                if before["stages"][field] != after["stages"][field]:
                    raise ValueError(f"Block {block} {arm} changed native {field}")
            stock_hash = before["stages"]["projection"]["qkvz"]
        if (any(actual[key] != old[key] for key in stable)
                or sha(frame["inputs"]) != input_hash or sha(frame["stock"]) != stock_hash
                or sha(frame["inputs"]) != guard["input_sha256"]
                or sha(frame["stock"]) != guard["stock_sha256"]
                or sha(weight) != guard["weight_sha256"] or sha(weight) != receipt["weight_sha256"]
                or (receipt["position"], receipt["rank"], receipt["section"]) != (56, 0, section)
                or any(receipt[key] != guard[key] for key in ("step", "slot"))
                or not receipt["preserved_other_rows_and_section"]
                or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2):
            raise ValueError(f"Block {block} {arm} shared projection guard failed")
        reference, _ = certify_tiled_fp64_bf16_projection(frame["inputs"], weight)
        effective = reference
        selected = reference
        stock_selected = frame["stock"]
        if section == "z":
            selected = reference[:, PARTS["z"]]
            stock_selected = frame["stock"][:, PARTS["z"]]
            effective = frame["stock"].clone()
            effective[:, PARTS["z"]] = selected
        if differing(reference, frame["exact"]) or sha(effective) != receipt["effective_sha256"]:
            raise ValueError(f"Block {block} {arm} replay failed independent certification")
        exits = []
        for rank in (0, 1):
            packet = f"packet-rank-{rank}-step-{receipt['step']:03}.json"
            now, before = (read(path / packet) for path in (observer, old_observer))
            if any(now[key] != before[key] for key in geometry):
                raise ValueError(f"Block {block} {arm} rank {rank} geometry changed")
            for path in old_observer.glob(f"next-wire-*-causal*-rank-{rank}.json"):
                if path.read_bytes() != (observer / path.name).read_bytes():
                    raise ValueError(f"Earlier substitution changed: {path.name}")
            name = f"next-wire-decoder-rank-{rank}.json"
            new_layers, old_layers = (read(path / name)["layers"] for path in (observer, old_observer))
            if set(new_layers) != {str(layer) for layer in range(40)} or any(
                new_layers[str(layer)] != old_layers[str(layer)] for layer in range(block)
            ):
                raise ValueError(f"Block {block} {arm} changed an earlier exit or exit coverage")
            exits.append(new_layers)
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                name = wave + suffix
                if (panel / name).read_bytes() != (control / name).read_bytes():
                    raise ValueError(f"Block {block} {arm} observer-off control changed")
        current, prior = (
            read_emissions(path, prefix_arm=arm, successor=True, next_wire=True)["frames"]
            for path in (panel, control)
        )
        if [row for row in current if row["query_positions"][0] != 56] != [
            row for row in prior if row["query_positions"][0] != 56
        ]:
            raise ValueError(f"Block {block} {arm} changed prior verifier packets")
        focal = [row for row in current if row["query_positions"][0] == 56]
        if len(focal) != 2 or focal[0]["score_hashes"] != focal[1]["score_hashes"]:
            raise ValueError(f"Block {block} {arm} verifier evidence differs across ranks")
        wave = "solo_before" if arm == "solo" else "paired_first"
        wire, original = (read(path / "on-positions.json")[wave] for path in (panel, control))
        if (wire["csharp-first-duplicate"] != original["csharp-first-duplicate"]
                or [row for row in wire["transaction-retry"] if row["query_position"] < 56]
                != [row for row in original["transaction-retry"] if row["query_position"] < 56]):
            raise ValueError(f"Block {block} {arm} changed the frozen peer or focal prefix")
        stream = read(panel.parent / "restored-stream.json")
        if not all(stream[key] for key in ("done", "content_chunks", "finish_events")):
            raise ValueError(f"Block {block} {arm} streaming restoration failed")
        report[arm] = dict(input_sha256=sha(frame["inputs"]), reference_sha256=sha(selected),
                           stock_differences=differing(stock_selected, selected),
                           boundaries=actual, exits=exits, first_query_hashes=focal[0]["first_query_hashes"],
                           focal_wire=next(row for row in wire["transaction-retry"] if row["query_position"] == 56))
    left, right = report["solo"], report["mixed"]
    if any(left[key] != right[key] for key in ("input_sha256", "reference_sha256")):
        raise ValueError(f"Block {block} canonical outputs differ across batch geometry")
    result = {"first_unequal_exit": [
        next((layer for layer in range(40) if a[str(layer)] != b[str(layer)]), None)
        for a, b in zip(left.pop("exits"), right.pop("exits"), strict=True)
    ]}
    return {**result, "arms": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "checkpoint", "frozen_receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--block14-baseline", type=Path)
    parser.add_argument("--native-gdn14", action="store_true")
    parser.add_argument("--gdn14-causal-baseline", type=Path)
    parser.add_argument("--block18-baseline", type=Path)
    parser.add_argument("--native-gdn18", action="store_true")
    parser.add_argument("--gdn18-causal-baseline", type=Path)
    parser.add_argument("--gdn18-output-baseline", type=Path)
    args = parser.parse_args()
    output_baseline = vars(args).pop("gdn18_output_baseline")
    causal18_baseline = vars(args).pop("gdn18_causal_baseline")
    native18 = vars(args).pop("native_gdn18")
    block18_baseline = vars(args).pop("block18_baseline")
    causal_baseline = vars(args).pop("gdn14_causal_baseline")
    native = vars(args).pop("native_gdn14")
    if native and args.block14_baseline is None:
        parser.error("--native-gdn14 requires --block14-baseline")
    baseline = vars(args).pop("block14_baseline")
    torch.set_num_threads(2)
    report = assess(**vars(args))
    if baseline is not None:
        previous = read(baseline)
        previous["first_unequal_exit"] = {int(k): v for k, v in previous["first_unequal_exit"].items()}
        report = assess_block14(args.solo, args.mixed, report, previous, native=native)
    if causal_baseline is not None:
        report = assess_gdn14_causal(args.solo, args.mixed, args.checkpoint, report, read(causal_baseline))
    if block18_baseline is not None:
        previous = read(block18_baseline)
        previous["causal"]["first_unequal_exit"] = {
            int(k): v for k, v in previous["causal"]["first_unequal_exit"].items()}
        previous["certified_gdn14"] = {int(k): v for k, v in previous["certified_gdn14"].items()}
        report = assess_block18(args.solo, args.mixed, report, previous, native=native18)
    if causal18_baseline is not None:
        previous = read(causal18_baseline)
        combined = previous["combined"]
        certified14 = {int(rank): cell for rank, cell in combined["certified_gdn14"].items()}
        if report["certified_gdn14"] != certified14:
            raise ValueError("Block 18 replay changed the certified Block 14 rows")
        next_report = assess_gdn14_causal(
            args.solo, args.mixed, args.checkpoint, report["causal"],
            {"causal": combined["causal"], "native_gdn18": previous["native_gdn18"]}, block=18,
        )
        report["certified_gdn18"] = next_report["certified_gdn18"]
    if output_baseline is not None:
        report = assess_gdn18_output(args.solo, args.mixed, args.checkpoint, report, read(output_baseline))
    print(json.dumps(report, indent=2))

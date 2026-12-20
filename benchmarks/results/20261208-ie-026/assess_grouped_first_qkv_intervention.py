"""Grade the single-row canonical Q intervention in both native placements."""

import argparse
import json
from pathlib import Path

from assess_first_decode_boundaries import read
from qwen_r9700_lab.qwen4_forced_worker import (
    BLOCK3_DECODE_SITES, BLOCK4_DECODE_SITES, BLOCK10_DECODE_SITES, BLOCK10_HC_SITES,
    CARRY_DECODE_SITES, HC10_DECODE_SITES, BLOCK15_DECODE_SITES, LATE_CARRY_DECODE_SITES, QSA15_OUT_DECODE_SITES,
    BLOCK16_DECODE_SITES, BLOCK17_DECODE_SITES, BLOCK17_CARRY_SITES, BLOCK19_DECODE_SITES, BLOCK20_21_CARRY_SITES, BLOCK20_21_RAW_SITES, BLOCK22_DECODE_SITES, BLOCK22_RAW_SITE, BLOCK23_24_DECODE_SITES, BLOCK24_RAW_SITE, TAIL_CARRY_DECODE_SITES, BLOCK31_DECODE_SITES, EARLY_GDN_PANEL_SITES, ATTN_HC0_PANEL_SITES, HC0_OPERAND_POSITIONS, EARLY_CARRY_PLE_PANEL_SITES,
    QSA7_PANEL_SITES, QSA7_LOCAL_PANEL_SITES, GDN_FAMILY_PANEL_SITES, LAYER2_CARRY_PANEL_SITES,
    POST_PACKED_FRONTIER_SITES, RESIDUAL_FRONTIER_SITES, COMBINED_FRONTIER_SITES, MOE5_FRONTIER_SITES, SHARED5_INTERNAL_SITES, GDN20_FRONTIER_SITES, SUCCESSOR_OUTPUT_TRACE_SITES, SUCCESSOR_STATE_TRACE_SITES, QSA27_GDN21_TRACE_SITES, GDN28_TRACE_SITES, MOE28_TRACE_SITES, MOE28_OPERATOR_SITES, GDN30_TRACE_SITES, grouped_moe_sites, grouped_qsa_sites, HC35_GROUPED_SITES, grouped_block39_sites, ATTN_HC39_GROUPED_SITES, TAIL_RESIDUAL_GROUPED_SITES, BLOCK38_RESIDUAL_SITES, BLOCK36_SUCCESSOR_SITES, block21_successor_sites,
)


def assess_block6_position52(run, before, *, block10_before=None, prefill_head=False):
    """Grade the new causal row against its fully graded predecessor."""
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("Position 52 replay did not close cleanly")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or not stream["content_chunks"] or stream["finish_events"] != 1:
        raise ValueError("Position 52 replay did not restore the streaming endpoint")
    root = run / "observer/forced-mode"
    if prefill_head and block10_before is None:
        raise ValueError("Prefill head replay requires the combined score-window baseline")
    plan = read(root / "gdn6-successor-recurrent-causal.json")
    if (plan["run"], plan["position"], plan["rank"], plan["coordinate"]) != (before.name, 52, 0, [813]):
        raise ValueError("Position 52 causal plan changed")
    prior = before / "observer/forced-mode"
    bracket, frozen = [read(path / "peer-bracket.json") for path in (root, prior)]
    solo, old_solo = [read(path / "solo-trace-score.json") for path in (root, prior)]
    if bracket["before"] != bracket["after"] or bracket["before"] != frozen["before"]:
        raise ValueError("Position 52 replay changed the bracket")
    focal, = [key for key, value in bracket["before"].items() if value["history_sha256"] == solo["history_sha256"]]
    peer, = set(bracket["before"]) - {focal}
    if bracket["prepared"][peer] != frozen["prepared"][peer]:
        raise ValueError("Position 52 intervention changed peer scores")
    if block10_before is None and bracket["prepared"][focal] != frozen["prepared"][focal]:
        raise ValueError("Position 52 solo intervention changed grouped scores")
    if block10_before is not None:
        block10_root = block10_before / "observer/forced-mode"
        block10_plan = read(root / "gdn10-successor-recurrent-causal.json")
        block10_projection = read(root / "gdn10-out-pos52-rank1-certificate.json")
        if ((block10_plan["position"], block10_plan["layer"], block10_plan["rank"],
             len(block10_plan["coordinate"])) != (52, 10, 0, 16)
                or block10_projection["stock_vs_reference_indices"] != {"solo": [], "grouped": [1450]}):
            raise ValueError("Combined Block 10 certificate changed its coordinates")
        reference_bracket = read(block10_root / "peer-bracket.json")
        reference_grouped = reference_bracket["prepared"][focal]
        new_grouped = bracket["prepared"][focal]
        if (reference_bracket["before"] != bracket["before"]
                or {k: v for k, v in reference_grouped.items() if k != "rows"}
                    != {k: v for k, v in new_grouped.items() if k != "rows"}
                or any({k: v for k, v in a.items() if k != "sha256"}
                       != {k: v for k, v in b.items() if k != "sha256"}
                       or (a["position"] < 52 and not (prefill_head and a["position"] == 48) and a != b)
                       for a, b in zip(reference_grouped["rows"], new_grouped["rows"], strict=True))):
            raise ValueError("Block 10 changed grouped geometry or earlier scores")

    def indexed(rows):
        result = {row["position"]: row for row in rows}
        if list(result) != list(range(48, 64)) or len(rows) != 16:
            raise ValueError("Position 52 replay changed the score span")
        return result

    current_solo = indexed(solo["rows"])
    prior_solo = indexed(old_solo["rows"])
    grouped = indexed(bracket["prepared"][focal]["rows"])
    if ({key: value for key, value in solo.items() if key != "rows"}
            != {key: value for key, value in old_solo.items() if key != "rows"}
            or any({k: v for k, v in current_solo[pos].items() if k != "sha256"}
                   != {k: v for k, v in row.items() if k != "sha256"} for pos, row in prior_solo.items())
            or any(current_solo[pos] != row for pos, row in prior_solo.items()
                   if pos < 52 and not (prefill_head and pos == 48))):
        raise ValueError("Position 52 replay changed the earlier solo scores or row geometry")

    receipts = {}
    decoder = {}
    block10_receipts = {}
    for filename, scores in (("raw-solo.jsonl", current_solo), ("raw-traced.jsonl", grouped)):
        rows = {}
        for line in (root / filename).read_text().splitlines():
            row = json.loads(line)
            if row["history_sha256"] == solo["history_sha256"] and row["position"] in scores:
                if row["position"] in rows:
                    raise ValueError("Position 52 replay emitted duplicate focal raw-logit rows")
                rows[row["position"]] = row["sha256"]
        if rows != {pos: row["sha256"] for pos, row in scores.items()}:
            raise ValueError("Position 52 causal grade disagrees with the raw-logit observer")
    ordered = ("embedding", *(f"exit.{layer:02d}" for layer in range(40)), "final.multistream", "final.sample")
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        receipt = read(root / f"gdn6-successor-recurrent-{arm}.json")
        if receipt != dict(position=52, index=3, rank=0, rows=rows,
                           coordinates=plan["coordinate"] if arm == "solo" else [],
                           output_sha256=plan["reference_sha256"],
                           state_writes_sha256=plan["packet_sha256"][arm]["written"]):
            raise ValueError("Position 52 substitution failed its state-preserving replay")
        receipts[arm] = receipt
        if block10_before is not None:
            recurrent = read(root / f"gdn10-successor-recurrent-{arm}.json")
            projection = read(root / f"{prefix}first-decode-panel-gdn10-out-pos52-rank1-position-52-rank-1.json")
            if (recurrent != dict(position=52, index=3, rank=0, rows=rows,
                                 coordinates=block10_plan["coordinate"] if arm == "solo" else [],
                                 output_sha256=block10_plan["reference_sha256"],
                                 state_writes_sha256=block10_plan["packet_sha256"][arm]["written"])
                    or projection != dict(position=52, index=3, rank=1, rows=rows,
                                          coordinates=block10_projection["stock_vs_reference_indices"][arm],
                                          effective_sha256=block10_projection["payload"]["reference_sha256"],
                                          unchanged_rows=True)):
                raise ValueError("Combined Block 10 intervention escaped its frozen rank or row")
            block10_receipts[arm] = dict(recurrence=recurrent, projection=projection)
        decoder[arm] = {}
        for rank in (0, 1):
            filename = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            frame, previous = [read(path / filename) for path in (root, prior)]
            if ((frame["position"], frame["index"], frame["native_rows"], frame["rank"]) != (52, 3, rows, rank)
                    or frame["history_sha256"] != previous["history_sha256"]
                    or any(frame["boundaries"][site] != previous["boundaries"][site]
                           for site in ("embedding", *(f"exit.{layer:02d}" for layer in range(6))))
                    or (rank == 0 and frame["boundaries"]["gdn6.recurrent"]["sha256"] != plan["reference_sha256"])
                    or (arm == "grouped" and block10_before is None and frame != previous)):
                raise ValueError("Position 52 replay changed the authenticated decoder placement or prefix")
            if block10_before is not None:
                frozen_frame = read(block10_root / filename)
                if (any(frame["boundaries"][site] != frozen_frame["boundaries"][site] for site in ordered[:11])
                        or (rank == 0 and frame["boundaries"]["gdn10.recurrent"]["sha256"]
                            != block10_plan["reference_sha256"])):
                    raise ValueError("Block 10 changed its upstream decoder or failed live recurrence authentication")
            decoder[arm][rank] = frame["boundaries"]
    report = dict(run=run.name, predecessor=before.name, restored_stream=stream,
                stock_bracket_exact=True, peer_full_logit_rows_exact=16, recurrence_receipts=receipts,
                position52_full_logits_exact=current_solo[52]["sha256"] == grouped[52]["sha256"],
                different_logit_positions=[pos for pos in grouped if current_solo[pos]["sha256"] != grouped[pos]["sha256"]],
                changed_solo_logit_positions=[pos for pos in prior_solo
                                             if current_solo[pos]["sha256"] != prior_solo[pos]["sha256"]],
                position52_decoder_differences={
                    rank: [site for site in ordered if decoder["solo"][rank][site] != decoder["grouped"][rank][site]]
                    for rank in (0, 1)
                })

    if prefill_head:
        certificate = read(root / "head48-canonical.json")
        if ((certificate["position"], certificate["vocab_size"], certificate["rank_assembly_matches_raw_logits"])
                != (48, 248320, True)
                or any(scores[48]["sha256"] != certificate["assembled_reference_sha256"]
                       for scores in (current_solo, grouped))):
            raise ValueError("Position 48 full-vocabulary output differs from its independent reference")
        head_receipts = {}
        for arm, prefix, native_arm, rows in (("solo", "solo-", "solo", 1), ("grouped", "", "mixed", 2)):
            for rank in (0, 1):
                cell = certificate["ranks"][str(rank)]
                receipt = read(root / f"head48-canonical-{native_arm}-rank-{rank}.json")
                head = read(root / f"{prefix}first-decode-panel-head-position-48-rank-{rank}.json")
                if (receipt != dict(position=48, rank=rank, rows=rows, index=0,
                                    changed=cell[native_arm]["differences_vs_reference"],
                                    effective_sha256=cell["reference_sha256"], peer_rows_exact=True)
                        or head["boundaries"]["head.local"]["sha256"] != cell[native_arm]["stock_sha256"]
                        or head["boundaries"]["head.input"]["sha256"] != cell["input_sha256"]):
                    raise ValueError("Position 48 head replay escaped its authenticated row or shard")
                head_receipts[f"{rank}:{arm}"] = receipt
        report["prefill_head_receipts"] = head_receipts
    if block10_before is not None:
        report["block10_receipts"] = block10_receipts
        report["changed_grouped_logit_positions"] = [
            row["position"] for row in reference_grouped["rows"] if grouped[row["position"]] != row
        ]
    return report


def assess_mlp14_causal(run, original, block10_before, passive, *, prefill_head=False, gdn20=False):
    """Grade the Block 14 shared correction against its passive operand witness."""
    trace = assess_block6_position52(run, original, block10_before=block10_before, prefill_head=prefill_head)
    stock = assess_block6_position52(passive, original, block10_before=block10_before)
    root, prior = [path / "observer/forced-mode" for path in (run, passive)]
    if trace["block10_receipts"] != stock["block10_receipts"]:
        raise ValueError("Block 14 intervention changed the earlier Block 10 corrections")
    cell = read(root / "shared14-gate-up-causal-certificate.json")
    if cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [469]}:
        raise ValueError("Block 14 shared certificate changed its displacement")
    receipts = {}
    boundary_rows = {}
    frozen_sites = ("exit.13", "layer14.attention_result", "layer14.mlp_input", "mlp14.experts_input",
                    "mlp14.router_logits", "mlp14.routed_output", "mlp14.shared_gate_up", "mlp14.shared_gate")
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        receipt = read(root / f"{prefix}first-decode-panel-shared14-gate-up-causal-position-52-rank-1.json")
        if receipt != dict(position=52, rank=1, rows=rows, index=3,
                           coordinates=cell["stock_vs_reference_indices"][arm],
                           effective_sha256=cell["payload"]["reference_sha256"], unchanged_rows=True):
            raise ValueError("Block 14 intervention escaped the certified shared row")
        receipts[arm] = receipt
        boundary_rows[arm] = {}
        for rank in (0, 1):
            name = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            new, old = [read(path / name) for path in (root, prior)]
            if (any(new["boundaries"][site] != old["boundaries"][site] for site in frozen_sites)
                    or (arm == "solo" and not gdn20 and (
                        {k: v for k, v in new.items() if k != "boundaries"}
                        != {k: v for k, v in old.items() if k != "boundaries"}
                        or any(new["boundaries"].get(site) != value
                               for site, value in old["boundaries"].items())))
                    or (rank == 1 and new["boundaries"]["mlp14.shared_gate_up"]["sha256"]
                        != cell["payload"]["stock_sha256"][arm])):
                raise ValueError("Block 14 intervention changed the passive controls")
            boundary_rows[arm][rank] = new["boundaries"]
    sites = ("mlp14.shared_down_input", "mlp14.shared_down", "mlp14.shared_output", "layer14.mlp_result", "exit.14")
    trace["block14_receipts"] = receipts
    trace["block14_effective_exact"] = {
        rank: {site: boundary_rows["solo"][rank][site] == boundary_rows["grouped"][rank][site] for site in sites}
        for rank in (0, 1)
    }
    return trace


def assess_hc19_causal(run, original, block10_before, mlp14_passive, hc19_passive, *, prefill_head=False, gdn20=False):
    """Grade both rank-local corrections and verify that injection stays exact."""
    trace = assess_mlp14_causal(run, original, block10_before, mlp14_passive,
                              prefill_head=prefill_head, gdn20=gdn20)
    previous = assess_mlp14_causal(hc19_passive, original, block10_before, mlp14_passive)
    if trace["block14_receipts"] != previous["block14_receipts"]:
        raise ValueError("Block 19 intervention changed the earlier Block 14 correction")
    root, prior = [path / "observer/forced-mode" for path in (run, hc19_passive)]
    receipts = {}
    boundaries = {}
    # The carried-block tap is taken at layer 20 entry, after this intervention.
    frozen = ("layer19.input", "layer19.carried_injection", "layer19.after_ple",
              "layer19.attention_residual", "layer19.attention_injection", "attn_hc19.residual_out",
              "attn_hc19.norm", "attn_hc19.down_packed", "attn_hc19.injection_out")
    for rank in (0, 1):
        marker = f"hc19-packed-r{rank}-causal"
        cell = read(root / f"{marker}-certificate.json")
        if (cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [180]}
                or not cell["input_exact"] or cell["reference_placement_indices"]):
            raise ValueError("Block 19 certificate no longer represents the single low-rank difference")
        boundaries[rank] = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-52-rank-{rank}.json")
            if receipt != dict(position=52, rank=rank, rows=rows, index=3, unchanged_rows=True,
                               coordinates=cell["stock_vs_reference_indices"][arm],
                               effective_sha256=cell["payload"]["reference_sha256"]):
                raise ValueError("Block 19 intervention changed its certified word or row")
            receipts[f"{rank}:{arm}"] = receipt
            name = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            new, old = [read(path / name) for path in (root, prior)]
            if (any(new["boundaries"][key] != old["boundaries"][key] for key in frozen)
                    or any(new["boundaries"][f"exit.{layer:02d}"] != old["boundaries"][f"exit.{layer:02d}"]
                           for layer in range(19))
                    or (arm == "solo" and not gdn20 and new != old)):
                raise ValueError("Block 19 intervention changed an earlier decoder output or injection")
            boundaries[rank][arm] = new["boundaries"]
    effective_sites = ("attn_hc19.down", "attn_hc19.down_replayed", "attn_hc19.silu", "attn_hc19.up",
                       "attn_hc19.mixed", "layer19.attention_input", "layer19.carried_block", "exit.19")
    trace["block19_receipts"] = receipts
    trace["block19_effective_exact"] = {
        rank: {site: arms["solo"][site] == arms["grouped"][site] for site in effective_sites}
        for rank, arms in boundaries.items()
    }
    return trace


def assess_gdn20_causal(run, original, block10_before, mlp14_passive, hc19_passive, reference_run):
    """Grade the output projection while preserving the native recurrent path."""
    trace = assess_hc19_causal(run, original, block10_before, mlp14_passive, hc19_passive,
                              prefill_head=True, gdn20=True)
    prior = assess_hc19_causal(reference_run, original, block10_before, mlp14_passive, hc19_passive,
                              prefill_head=True)
    if any(trace[key] != prior[key] for key in ("prefill_head_receipts", "block19_receipts", "block19_effective_exact")):
        raise ValueError("Block 20 intervention changed an earlier certified correction")
    root, baseline = [path / "observer/forced-mode" for path in (run, reference_run)]
    cell = read(root / "gdn20-out-pos52-rank0-certificate.json")
    if (not cell["input_exact"]
            or cell["stock_vs_reference_indices"] != {"solo": [1836], "grouped": [138, 184, 255, 434, 1836]}):
        raise ValueError("Block 20 projection certificate escaped the matched input or coordinates")
    receipts = {}
    effective = {}
    frozen = ("embedding", *(f"exit.{i:02d}" for i in range(20)), "layer20.attention_input",
              "gdn20.qkvz_raw", "gdn20.qkv", "gdn20.conv", "gdn20.recurrent", "gdn20.normalized", "gdn20.out_local")
    for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
        receipt = read(root / f"{prefix}first-decode-panel-gdn20-out-pos52-rank0-position-52-rank-0.json")
        if receipt != dict(position=52, rank=0, rows=width, index=3, unchanged_rows=True,
                           coordinates=cell["stock_vs_reference_indices"][arm],
                           effective_sha256=cell["payload"]["reference_sha256"]):
            raise ValueError("Block 20 changed an unselected projection word or row")
        receipts[arm] = receipt
        effective[arm] = {}
        for rank in (0, 1):
            filename = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            new, old = [read(path / filename) for path in (root, baseline)]
            if ({k: v for k, v in new.items() if k != "boundaries"}
                    != {k: v for k, v in old.items() if k != "boundaries"}
                    or any(new["boundaries"][site] != old["boundaries"][site] for site in frozen)):
                raise ValueError("Block 20 output intervention changed its earlier decoder or recurrent operands")
            effective[arm][rank] = new["boundaries"]
    sites = ("gdn20.out_reduced", "layer20.attention_result", "layer20.mlp_input", "layer20.mlp_result", "exit.20")
    trace["block20_receipts"] = receipts
    trace["block20_effective_exact"] = {
        rank: {site: effective["solo"][rank][site] == effective["grouped"][rank][site] for site in sites}
        for rank in (0, 1)
    }
    return trace


def assess_gdn21_history(run, original, block10_before, mlp14_passive, hc19_passive, gdn20_passive, predecessor):
    """Grade live K substitution and state writes against the native factorial."""
    trace = assess_gdn20_causal(run, original, block10_before, mlp14_passive, hc19_passive, gdn20_passive)
    stock = assess_gdn20_causal(predecessor, original, block10_before, mlp14_passive, hc19_passive, gdn20_passive)
    if trace["block20_receipts"] != stock["block20_receipts"]:
        raise ValueError("Block 21 history replay changed the prior correction")
    root, old = [path / "observer/forced-mode" for path in (run, predecessor)]
    plan = read(root / "gdn21-position50-51-native-k.json")
    if ((plan["run"], plan["positions"], plan["layer"], plan["rank"])
            != (predecessor.name, [50, 51], 21, 1)
            or len(plan["coordinates"]) != 2 or any(len(coordinates) != 1 for coordinates in plan["coordinates"])):
        raise ValueError("Block 21 history replay lacks the bounded two-word plan")
    receipts = {}
    effective = {}
    for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
        receipt = read(root / f"gdn21-position50-51-native-k-{arm}.json")
        cell = plan["arms"][arm]
        if ((receipt["positions"], receipt["rank"], receipt["rows"], receipt["coordinates"],
             receipt["written_sha256"], receipt["output_sha256"])
                != ([50, 51], 1, width, [[], []] if arm == "solo" else plan["coordinates"],
                    cell["written"], cell["output"])):
            raise ValueError("Block 21 live history replay did not reproduce the exact native witness")
        receipts[arm] = receipt
        for position in (51, 52):
            name = f"{prefix}first-decode-panel-decoder-position-{position}-rank-1.json"
            current, previous = [read(path / name) for path in (root, old)]
            frozen = ("gdn21.qkvz_raw", "gdn21.qkv", "gdn21.conv", "layer21.attention_input",
                      *(f"exit.{i:02d}" for i in range(21)))
            if (any(current["boundaries"][site] != previous["boundaries"][site] for site in frozen)
                    or current["boundaries"]["gdn21.recurrent"]["sha256"] != receipt[f"position{position}_sha256"]):
                raise ValueError("Block 21 history replay changed the upstream trace or observed recurrence")
        effective[arm] = {}
        for rank in (0, 1):
            name = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            effective[arm][rank] = read(root / name)["boundaries"]
    sites = ("gdn21.recurrent", "gdn21.normalized", "gdn21.out_local", "gdn21.out_reduced",
             "mlp21.experts_input", "mlp21.shared_gate_up_effective", "mlp21.shared_output", "exit.21")
    trace["block21_history_receipts"] = receipts
    trace["block21_effective_exact"] = {
        rank: {site: effective["solo"][rank][site] == effective["grouped"][rank][site] for site in sites}
        for rank in (0, 1)
    }
    return trace


def assess_gdn21_outputs(run, capture, original, block10_before, mlp14_passive, hc19_passive,
                         gdn20_passive, history_predecessor):
    """Grade a live projection intervention against the passive and native-history controls."""
    args = (original, block10_before, mlp14_passive, hc19_passive, gdn20_passive, history_predecessor)
    trace, baseline = [assess_gdn21_history(path, *args) for path in (run, capture)]
    if any(trace[key] != baseline[key] for key in (
        "recurrence_receipts", "block10_receipts", "block14_receipts", "block19_receipts",
        "block20_receipts", "block21_history_receipts", "prefill_head_receipts",
    )):
        raise ValueError("Block 21 projection replay changed an earlier intervention")
    root, passive = [path / "observer/forced-mode" for path in (run, capture)]
    receipts = {}
    boundaries = {}
    for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
        for marker, rank, coordinates in (
            ("gdn21-out-pos52-rank0", 0, [1559] if arm == "solo" else []),
            ("gdn21-out-pos52-rank1", 1, [] if arm == "solo" else [1191]),
            ("shared21-gate-up-pos52-rank1", 1, [] if arm == "solo" else [234]),
        ):
            cell = read(root / f"{marker}-certificate.json")
            receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-52-rank-{rank}.json")
            if receipt != dict(position=52, rank=rank, rows=width, index=3, unchanged_rows=True,
                               coordinates=coordinates, effective_sha256=cell["payload"]["reference_sha256"]):
                raise ValueError(f"Block 21 projection escaped the certified word: {arm} {marker}")
            receipts[f"{arm}:{marker}"] = receipt
        boundaries[arm] = {}
        for rank in (0, 1):
            filename = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            current, previous = [read(path / filename)["boundaries"] for path in (root, passive)]
            frozen = ("gdn21.normalized", "gdn21.out_local", "mlp21.experts_input",
                      "mlp21.shared_gate_up", "mlp21.routed_output")
            if any(current[site] != previous[site] for site in frozen):
                raise ValueError("Block 21 projection replay changed an authenticated stock operand or output")
            boundaries[arm][rank] = current
    scores = {}
    for label, path in (("candidate", root), ("passive", passive)):
        bracket = read(path / "peer-bracket.json")
        solo = read(path / "solo-trace-score.json")
        focal, = [key for key, value in bracket["before"].items() if value["history_sha256"] == solo["history_sha256"]]
        scores[label] = {
            "solo": {row["position"]: row for row in solo["rows"]},
            "grouped": {row["position"]: row for row in bracket["prepared"][focal]["rows"]},
        }
    changed = {}
    for arm in ("solo", "grouped"):
        current, previous = scores["candidate"][arm], scores["passive"][arm]
        if current.keys() != previous.keys() or any(current[position] != previous[position] for position in current if position < 52):
            raise ValueError("Block 21 projection replay changed earlier logits or score positions")
        changed[arm] = [position for position in current if current[position] != previous[position]]
    sites = ("gdn21.out_reduced", "mlp21.shared_gate_up_effective", "mlp21.shared_output", "exit.21")
    trace.update(block21_projection_receipts=receipts, position52_projection_baseline=capture.name,
                 changed_from_passive_focal_scores=changed,
                 position52_focal_logit_sha256={arm: scores["candidate"][arm][52]["sha256"] for arm in scores["candidate"]},
                 block21_projection_effective_exact={
                     rank: {site: boundaries["solo"][rank][site] == boundaries["grouped"][rank][site] for site in sites}
                     for rank in (0, 1)
                 })
    return trace


def assess_gdn25_output(run, passive, capture, original, block10_before, mlp14_passive,
                        hc19_passive, gdn20_passive, history_predecessor):
    """Verify Block 25 rank-local correction without changing the frozen prefix."""
    controls = (capture, original, block10_before, mlp14_passive, hc19_passive, gdn20_passive, history_predecessor)
    trace, stock = [assess_gdn21_outputs(path, *controls) for path in (run, passive)]
    for key in ("block21_projection_effective_exact", "block21_projection_receipts", "block21_history_receipts"):
        if trace[key] != stock[key]:
            raise ValueError("Block 25 changed an earlier qualified intervention")
    root, previous = [path / "observer/forced-mode" for path in (run, passive)]
    cell = read(root / "gdn25-out-pos52-rank1-certificate.json")
    reports, boundaries = {}, {}
    for arm, prefix, width, coordinates in (("solo", "solo-", 4, [719]), ("grouped", "", 8, [1310])):
        receipt = read(root / f"{prefix}first-decode-panel-gdn25-out-pos52-rank1-position-52-rank-1.json")
        if receipt != dict(position=52, rank=1, rows=width, index=3, coordinates=coordinates,
                           effective_sha256=cell["payload"]["reference_sha256"], unchanged_rows=True):
            raise ValueError("Block 25 replay escaped the certified rank, row or coordinate")
        reports[arm], boundaries[arm] = receipt, {}
        for rank in (0, 1):
            filename = f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json"
            current, prior = [read(path / filename)["boundaries"] for path in (root, previous)]
            stable = ("gdn25.normalized", "gdn25.recurrent", "gdn25.out_local", *(f"exit.{i:02d}" for i in range(25)))
            if any(current[site] != prior[site] for site in stable):
                raise ValueError("Block 25 replay mutated stock operands or upstream boundaries")
            boundaries[arm][rank] = current
    trace.update(block25_projection_receipts=reports, block25_projection_baseline=passive.name,
                 block25_effective_exact={rank: {site: boundaries["solo"][rank][site] == boundaries["grouped"][rank][site]
                                                 for site in ("gdn25.out_reduced", "exit.25")} for rank in (0, 1)})
    return trace



def assess_qsa27_mlp0_outputs(run, trace):
    """Authenticate both independent interventions in the same resident score window."""
    root = run / "observer/forced-mode"
    if (trace["run"] != run.name or trace["peer_full_logit_rows_exact"] != 16
            or not trace["stock_bracket_exact"] or not trace["restored_stream"]["done"]
            or len(trace["block25_projection_receipts"]) != 2):
        raise ValueError("Combined replay lost the authenticated score-window controls")
    receipts, observed = {}, {}
    for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
        receipts[arm], observed[arm] = {}, {}
        for rank in (0, 1):
            marker = f"qsa27-packed-pos52-rank{rank}"
            qsa = read(root / f"{prefix}first-decode-panel-{marker}-position-52-rank-{rank}.json")
            cell = read(root / f"{marker}-certificate.json")
            qsa_digest = cell["payload"]["reference_sha256"]
            if qsa != dict(position=52, rank=rank, rows=width, index=3, unchanged_rows=True,
                           coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=qsa_digest):
                raise ValueError("Block 27 QSA replay escaped the certified rank, row or coordinates")
            mlp = read(root / f"{prefix}first-decode-panel-mlp-hc0-causal-rank-{rank}.json")
            cell = read(root / "mlp-hc0-window-causal-certificate.json")["positions"]["53"][str(rank)]["down"]
            if mlp != dict(position=53, rank=rank, rows=width, index=0, peer_rows_exact=True,
                           coordinates=cell["stock_vs_reference_indices"][arm],
                           effective_sha256=cell["reference_sha256"][arm]):
                raise ValueError("Block 0 MLP replay escaped the certified rank, row or coordinates")
            receipts[arm][rank] = {"qsa27": qsa, "mlp_hc0": mlp}
            qsa_trace, mlp_trace = (
                read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")["boundaries"]
                for pos in (52, 53)
            )
            if qsa_trace["qsa27.effective_qkv_causal"]["sha256"] != qsa_digest:
                raise ValueError("Block 27 effective packed QKV does not match its reference")
            observed[arm][rank] = {
                "52": {site: qsa_trace[site] for site in
                       ("qsa27.effective_qkv_causal", "qsa27.projection-input", "qsa27.out_local",
                        "qsa27.out_reduced", "exit.27")},
                "53": {site: mlp_trace[site] for site in
                       ("successor.layer0.mlp.down", "successor.layer0.mlp.silu",
                        "successor.layer0.mlp.up", "successor.layer0.mlp.input", "exit.00")},
            }
    first_exits = {}
    for position in range(52, 64):
        first_exits[position] = {}
        for rank in (0, 1):
            name = f"first-decode-panel-decoder-position-{position}-rank-{rank}.json"
            solo, grouped = [read(root / f"{prefix}{name}")["boundaries"] for prefix in ("solo-", "")]
            first_exits[position][rank] = next(
                (layer for layer in range(40) if solo[f"exit.{layer:02d}"] != grouped[f"exit.{layer:02d}"]),
                None,
            )
    trace["first_mismatched_block_exits"] = first_exits
    trace["combined_projection_receipts"] = receipts
    trace["combined_projection_effective_exact"] = {
        rank: {
            pos: {site: value == observed["solo"][rank][pos][site] for site, value in sites.items()}
            for pos, sites in observed["grouped"][rank].items()
        } for rank in (0, 1)
    }
    return trace



def assess_later_shared_corrections(run, trace):
    """Bind the certified shared-expert substitutions and compare live downstream rows."""
    if (trace["run"] != run.name or not trace["stock_bracket_exact"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["restored_stream"]["done"]):
        raise ValueError("Later shared-expert replay lacks the frozen peer, stock or restoration controls")
    root = run / "observer/forced-mode"
    report = {}
    for layer, position in ((1, 58), (3, 53)):
        marker = f"shared{layer}-gate-up-pos{position}-rank0"
        cell = read(root / f"{marker}-certificate.json")
        receipts, placement = {}, {}
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-{position}-rank-0.json")
            if receipt != dict(position=position, index=(position-49) % 4, rank=0, rows=width, unchanged_rows=True,
                               coordinates=cell["stock_vs_reference_indices"][arm],
                               effective_sha256=cell["payload"]["reference_sha256"]):
                raise ValueError(f"Block {layer} shared gate/up escaped the certified row")
            receipts[arm] = receipt
            placement[arm] = {}
            for rank in (0, 1):
                name = f"{prefix}first-decode-panel-decoder-position-{position}-rank-{rank}.json"
                boundaries = read(root / name)["boundaries"]
                sites = tuple(f"later_mlp{layer}.{part}" for part in
                              ("router", "routed_input", "routed_output", "shared_down_input",
                               "shared_down", "shared_result")) + (f"exit.{layer:02d}",)
                placement[arm][rank] = {site: boundaries[site] for site in sites}
        report[position] = {
            "layer": layer, "receipts": receipts,
            "effective_exact": {rank: {site: value == placement["solo"][rank][site]
                                        for site, value in sites.items()}
                                for rank, sites in placement["grouped"].items()},
        }
    return report


def assess(run, mixed, decoder, block3, certificate, previous=None, gdn4=None, frontier=None, carry_frontier=None, hc_frontier=None, hc_causal_frontier=None, hc_certificate=None, block15_frontier=None, qsa15_out_frontier=None, qsa15_out_certificate=None, block17_frontier=None, block16_frontier=None, gdn16_frontier=None, gdn16_certificate=None, block19_frontier=None, *, qsa19_certificate=None, qsa19_baseline=None, block22_frontier=None, carry20_21_frontier=None, capture_frontier=None, gdn21_certificate=None, gdn21_baseline=None, gdn22_frontier=None, gdn22_certificate=None, gdn22_baseline=None, gdn22_out_certificate=None, gdn22_out_baseline=None, block23_24_frontier=None, gdn24_frontier=None, gdn24_certificate=None, gdn24_baseline=None, tail_carry_frontier=None, qsa31_frontier=None, qsa31_certificate=None, qsa31_baseline=None, head_certificate=None, head_baseline=None, score_window_baseline=None, early_gdn_baseline=None, gdn_state_baseline=None, hc0_window_baseline=None, hc0_operand_baseline=None, hc0_causal_certificate=None, hc0_causal_baseline=None, early_carry_ple_baseline=None, ple_causal_certificate=None, ple_causal_baseline=None):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("Experiment did not close cleanly")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or not stream["content_chunks"] or stream["finish_events"] != 1:
        raise ValueError("Restored experimental endpoint did not complete streaming")

    root = run / "observer/forced-mode"
    bracket = read(root / "peer-bracket.json")
    focal, = [owner for owner, record in bracket["before"].items()
              if record["history_sha256"] == mixed["history_sha256"]]
    peer, = set(bracket["before"]) - {focal}
    if (bracket["before"] != bracket["after"]
            or bracket["before"][peer] != mixed["stock_peer"]
            or bracket["before"][focal] != mixed["stock_focal"]
            or bracket["prepared"][peer] != mixed["stock_peer"]):
        raise ValueError("Peer logits or the frozen stock controls changed")
    solo = read(root / "solo-trace-score.json")
    grouped = bracket["prepared"][focal]
    position = certificate["position"]
    score_positions = [row["position"] for row in mixed["stock_focal"]["rows"]]
    for phase in (solo, grouped):
        if (phase["history_sha256"] != mixed["history_sha256"] or phase["committed"] != 16
                or [row["position"] for row in phase["rows"]] != score_positions):
            raise ValueError("Canonical intervention changed the forced history")
    for a, b in zip(grouped["rows"], mixed["stock_focal"]["rows"], strict=True):
        if {k: v for k, v in a.items() if k != "sha256"} != {k: v for k, v in b.items() if k != "sha256"}:
            raise ValueError("Canonical intervention changed grouped sampler row geometry")

    block4 = (root / "first-decode-block4-enabled").is_file()
    if block4 != (previous is not None):
        raise ValueError("Block 4 tracing requires the earlier causal receipt")
    applying_gdn4 = (root / "first-decode-qkvz-causal").is_file()
    if applying_gdn4 != (gdn4 is not None):
        raise ValueError("Block 4 substitution requires the independent QKVZ certificate")
    block10 = (root / "first-decode-block10-enabled").is_file()
    if block10 != (frontier is not None) or (block10 and not applying_gdn4):
        raise ValueError("Block 10 tracing requires the frozen Block 4 intervention")
    carry = (root / "first-decode-carry-enabled").is_file()
    if carry != (carry_frontier is not None) or (carry and not block10):
        raise ValueError("Carry tracing requires the frozen Block 10 operation trace")
    hc10 = (root / "first-decode-hc10-enabled").is_file()
    if hc10 != (hc_frontier is not None) or (hc10 and not carry):
        raise ValueError("HC tracing requires the frozen carry trace")
    applying_hc10 = (root / "first-decode-hc10-causal").is_file()
    if applying_hc10 != (hc_causal_frontier is not None and hc_certificate is not None):
        raise ValueError("The HC10 correction requires its matched operation trace and certificate")
    block15 = (root / "first-decode-block15-enabled").is_file()
    if block15 != (block15_frontier is not None) or (block15 and not applying_hc10):
        raise ValueError("Block 15 tracing requires the frozen Block 10 correction")
    qsa15_out = (root / "first-decode-qsa15-out-enabled").is_file()
    if qsa15_out != (qsa15_out_frontier is not None) or (qsa15_out and not block15):
        raise ValueError("The local projection requires the verified Block 15 trace")
    applying_qsa15 = (root / "first-decode-qsa15-out-causal").is_file()
    if applying_qsa15 != (qsa15_out_certificate is not None) or (applying_qsa15 and not qsa15_out):
        raise ValueError("QSA15 output correction requires its independent local certificate")
    block17 = (root / "first-decode-block17-enabled").is_file()
    if block17 != (block17_frontier is not None) or (block17 and not applying_qsa15):
        raise ValueError("The Block 17 trace requires the validated Block 15 intervention")
    block16 = (root / "first-decode-block16-enabled").is_file()
    if block16 != (block16_frontier is not None) or (block16 and not block17):
        raise ValueError("Block 16 tracing requires the verified Block 17 capture")
    applying_gdn16 = (root / "first-decode-gdn16-out-causal").is_file()
    if applying_gdn16 != (gdn16_frontier is not None and gdn16_certificate is not None):
        raise ValueError("Block 16 correction requires its frozen trace and local certificate")
    block19 = (root / "first-decode-block19-enabled").is_file()
    if block19 != (block19_frontier is not None) or (block19 and not applying_gdn16):
        raise ValueError("Block 19 tracing requires the validated Block 16 intervention")
    applying_qsa19 = (root / "first-decode-qsa19-out-causal").is_file()
    if applying_qsa19 != (qsa19_certificate is not None and qsa19_baseline is not None):
        raise ValueError("Block 19 intervention requires its frozen trace and certificate")
    block22 = (root / "first-decode-block22-enabled").is_file()
    if block22 != (block22_frontier is not None) or (block22 and not applying_qsa19):
        raise ValueError("Block 22 tracing requires the verified Block 19 intervention")
    carry20_21 = (root / "first-decode-carry20-21-enabled").is_file()
    if carry20_21 != (carry20_21_frontier is not None) or (carry20_21 and not block22):
        raise ValueError("Carry tracing requires the verified Block 22 input trace")
    capture20_21 = (root / "first-decode-gdn20-21-operands").is_file()
    if capture20_21 != (capture_frontier is not None) or (capture20_21 and not carry20_21):
        raise ValueError("Projection capture requires the verified carry trace")
    applying_gdn21 = (root / "first-decode-gdn21-qkvz-causal").is_file()
    if applying_gdn21 != (gdn21_certificate is not None and gdn21_baseline is not None) or (
            applying_gdn21 and not capture20_21):
        raise ValueError("Block 21 intervention requires frozen operands and their certificate")
    capture22 = (root / "first-decode-gdn22-operands").is_file()
    if capture22 != (gdn22_frontier is not None) or (capture22 and not applying_gdn21):
        raise ValueError("Block 22 projection capture requires the verified Block 21 correction")
    applying_gdn22 = (root / "first-decode-gdn22-qkvz-solo-causal").is_file()
    if applying_gdn22 != (gdn22_certificate is not None and gdn22_baseline is not None) or (
            applying_gdn22 and not capture22):
        raise ValueError("Block 22 stock solo probe requires frozen operands and their certificate")
    applying_gdn22_out = (root / "first-decode-gdn22-out-causal").is_file()
    if applying_gdn22_out != (gdn22_out_certificate is not None and gdn22_out_baseline is not None) or (
            applying_gdn22_out and not applying_gdn22):
        raise ValueError("Block 22 output correction requires frozen post-QKVZ operands")
    block23_24 = (root / "first-decode-block23-24-enabled").is_file()
    if block23_24 != (block23_24_frontier is not None) or (block23_24 and not applying_gdn22_out):
        raise ValueError("Block 23/24 tracing requires the verified Block 22 output correction")
    capture24 = (root / "first-decode-gdn24-operands").is_file()
    if capture24 != (gdn24_frontier is not None) or (capture24 and not block23_24):
        raise ValueError("Block 24 operands require the verified Blocks 23/24 trace")
    applying_gdn24 = (root / "first-decode-gdn24-qkvz-causal").is_file()
    if applying_gdn24 != (gdn24_certificate is not None and gdn24_baseline is not None) or (
            applying_gdn24 and not capture24):
        raise ValueError("Block 24 intervention requires the verified projection capture")
    tail_carry = (root / "first-decode-tail-carry-enabled").is_file()
    if tail_carry != (tail_carry_frontier is not None) or (tail_carry and not applying_gdn24):
        raise ValueError("Tail carry trace requires the verified Block 24 intervention")
    capture31 = (root / "first-decode-qsa31-operands").is_file()
    if capture31 != (qsa31_frontier is not None) or (capture31 and not tail_carry):
        raise ValueError("Block 31 capture requires the verified tail carry sweep")
    applying_qsa31 = (root / "first-decode-qsa31-qkv-solo-causal").is_file()
    if applying_qsa31 != (qsa31_certificate is not None and qsa31_baseline is not None) or (
            applying_qsa31 and not capture31):
        raise ValueError("Block 31 stock-solo replay requires its verified operands")
    applying_head = (root / "first-decode-head-stock-solo-causal").is_file()
    if applying_head != (head_certificate is not None and head_baseline is not None) or (
            applying_head and not applying_qsa31):
        raise ValueError("Vocabulary intervention requires the verified post-Block-31 capture")
    score_window = (root / "first-decode-panel-enabled").is_file()
    if score_window != (score_window_baseline is not None) or (score_window and not applying_head):
        raise ValueError("Score-window trace requires the verified position-49 replay")
    early_gdn = (root / "first-decode-panel-early-gdn").is_file()
    if early_gdn != (early_gdn_baseline is not None) or (early_gdn and not score_window):
        raise ValueError("Early GDN trace requires the verified score-window sweep")
    gdn_state = (root / "first-decode-panel-gdn-state").is_file()
    if gdn_state != (gdn_state_baseline is not None) or (gdn_state and not early_gdn):
        raise ValueError("GDN entry capture requires the frozen detailed score window")
    hc0_window = (root / "first-decode-panel-hc0").is_file()
    if hc0_window != (hc0_window_baseline is not None) or (hc0_window and not gdn_state):
        raise ValueError("Block 0 HyperConnection trace requires the frozen GDN entry sweep")
    hc0_operands = (root / "first-decode-panel-hc0-operands").is_file()
    if hc0_operands != (hc0_operand_baseline is not None) or (hc0_operands and not hc0_window):
        raise ValueError("Block 0 HyperConnection operands require the verified detailed window")
    applying_hc0 = (root / "first-decode-panel-hc0-causal").is_file()
    if applying_hc0 != (hc0_causal_certificate is not None and hc0_causal_baseline is not None) or (applying_hc0 and not hc0_operands):
        raise ValueError("Block 0 causal replay requires its verified native operand panel")

    ple_operands = (root / "first-decode-panel-ple-operands").is_file()
    qsa7_panel = (root / "first-decode-panel-qsa7").is_file()
    qsa7_causal = (root / "first-decode-panel-qsa7-causal").is_file()
    packed_causal = (root / "first-decode-panel-gdn-packed-causal").is_file()
    gdn_family_baseline = root / "first-decode-panel-gdn-family.json"
    post_packed_baseline = root / "first-decode-panel-post-packed.json"
    residual_frontier_baseline = root / "first-decode-panel-residual-frontiers.json"
    residual_causal = (root / "first-decode-panel-residual-causal").is_file()
    combined_frontier_baseline = root / "first-decode-panel-combined-frontiers.json"
    moe5_gdn18_baseline = root / "first-decode-panel-moe5-gdn18.json"
    packed_followup_baseline = root / "packed-followup-baseline.json"
    shared5_gdn20_baseline = root / "first-decode-panel-shared5-gdn20.json"
    gdn17_pos51_baseline = root / "gdn17-pos51-causal-baseline.json"
    successor_outputs = root / "first-decode-panel-successor-outputs.json"
    gdn17_out_baseline = root / "gdn17-out-pos51-baseline.json"
    qsa23_gdn6_causal = root / "qsa23-gdn6-causal-baseline.json"
    solo_change_position = 50 if qsa23_gdn6_causal.is_file() else 51 if gdn17_pos51_baseline.is_file() else 52

    def frozen_solo_before_gdn17(observed, frozen):
        if not gdn17_pos51_baseline.is_file():
            return observed == frozen
        return all(value == frozen[pos] for pos, value in observed.items() if int(pos) < solo_change_position)
    gdn2_producer = (root / "first-decode-panel-gdn2-producer").is_file()
    frontier_outputs = (root / "first-decode-panel-frontier-output-3").is_file()
    if frontier_outputs != (root / "first-decode-panel-frontier-output-17").is_file():
        raise ValueError("Both declared frontier corrections must be present")
    if (root / "first-decode-panel-qsa7-local").is_file() and not qsa7_panel:
        raise ValueError("QSA7 local trace requires the parent observation panel")
    qsa7_sites = QSA7_PANEL_SITES
    if (root / "first-decode-panel-qsa7-local").is_file():
        qsa7_sites += QSA7_LOCAL_PANEL_SITES
    early_carry_ple = (root / "first-decode-panel-early-carry-ple").is_file()
    if early_carry_ple != (early_carry_ple_baseline is not None) or (early_carry_ple and not applying_hc0):
        raise ValueError("Early carry and PLE trace requires the verified Block 0 correction")

    applying_ple = (root / "first-decode-panel-ple-causal").is_file()
    if applying_ple != (ple_causal_certificate is not None and ple_causal_baseline is not None) or (
            applying_ple and not ple_operands):
        raise ValueError("PLE replay requires frozen operand evidence for every scored row")
    first_changed_position = 50 if applying_ple else 53 if applying_hc0 else None

    def frozen_prefix(observed, frozen):
        return all(value == frozen[str(pos)] for pos, value in observed.items()
                   if first_changed_position is None or int(pos) < first_changed_position)

    def frozen_solo(observed, frozen):
        return frozen_prefix(observed, frozen) if packed_causal else observed == frozen

    def frozen_logits(observed, frozen):
        return frozen_solo(observed["solo"], frozen["solo"]) and frozen_prefix(observed["grouped"], frozen["grouped"])

    head_receipts = {"solo": {}, "grouped": {}}
    qsa31_receipts = {"solo": {}, "grouped": {}}
    block31_sites = BLOCK31_DECODE_SITES + (("qsa31.qkv_stock_solo",) if applying_qsa31 else ())
    gdn24_receipts = {"solo": {}, "grouped": {}}
    block23_24_sites = BLOCK23_24_DECODE_SITES + ((BLOCK24_RAW_SITE,) if capture24 else ())
    if applying_gdn24:
        block23_24_sites += ("gdn24.qkvz_canonical",)
    gdn22_out_receipts = {"solo": {}, "grouped": {}}
    gdn22_receipts = {"solo": {}, "grouped": {}}
    block22_sites = (*BLOCK22_DECODE_SITES[:-2], BLOCK22_RAW_SITE, *BLOCK22_DECODE_SITES[-2:]) if capture22 else BLOCK22_DECODE_SITES
    if applying_gdn22:
        block22_sites = (*block22_sites[:-2], "gdn22.qkvz_stock_solo", *block22_sites[-2:])
    if applying_gdn22_out:
        block22_sites = (*block22_sites[:-2], "gdn22.out_canonical", *block22_sites[-2:])
    gdn21_receipts = {"solo": {}, "grouped": {}}
    carry_sites = BLOCK20_21_CARRY_SITES + (BLOCK20_21_RAW_SITES if capture20_21 else ())
    if applying_gdn21:
        carry_sites += ("gdn21.qkvz_canonical",)
    qsa19_receipts = {"solo": {}, "grouped": {}}
    traces = {}
    gdn16_receipts = {}
    qsa15_receipts = {}
    hc_receipts = {}
    hc_routes = {}
    receipts = {}
    gdn4_receipts = {}
    predecessor = ["embedding", *(f"exit.{i:02d}" for i in range(3))]
    sites = [*predecessor, *BLOCK3_DECODE_SITES,
             *(f"exit.{i:02d}" for i in range(3, 40)), "final.multistream", "final.sample",
             "head.input", "head.local"]
    if block4:
        offset = sites.index("exit.04")
        sites[offset:offset] = BLOCK4_DECODE_SITES
    if block10:
        offset = sites.index("exit.10")
        sites[offset:offset] = BLOCK10_DECODE_SITES
    if carry:
        for layer in range(11):
            offset = sites.index(f"exit.{layer:02d}") + 1
            sites[offset:offset] = CARRY_DECODE_SITES[2 * layer:2 * layer + 2]
        offset = sites.index("layer10.attention_input")
        sites[offset:offset] = BLOCK10_HC_SITES[:2]
        offset = sites.index("layer10.mlp_input")
        sites[offset:offset] = BLOCK10_HC_SITES[2:]
    if hc10:
        offset = sites.index("layer10.mlp_hc.residual_out")
        sites[offset:offset] = HC10_DECODE_SITES
        if applying_hc10:
            sites.insert(sites.index("layer10.hc_mix.down_packed") + 1, "layer10.hc_mix.down_effective")
    if block15:
        for layer in range(11, 16):
            offset = sites.index(f"exit.{layer:02d}") + 1
            index = 2 * (layer - 11)
            sites[offset:offset] = LATE_CARRY_DECODE_SITES[index:index + 2]
        offset = sites.index("exit.15")
        sites[offset:offset] = BLOCK15_DECODE_SITES
    if qsa15_out:
        offset = sites.index("qsa15.projection-output")
        sites[offset:offset] = QSA15_OUT_DECODE_SITES
        if applying_qsa15:
            sites.insert(sites.index("qsa15.out_local") + 1, "qsa15.out_effective")
    if block17:
        offset = sites.index("exit.16") + 1
        sites[offset:offset] = BLOCK17_CARRY_SITES[:2] + BLOCK17_DECODE_SITES
        offset = sites.index("exit.17") + 1
        sites[offset:offset] = BLOCK17_CARRY_SITES[2:]
    if block16:
        offset = sites.index("exit.16")
        sites[offset:offset] = BLOCK16_DECODE_SITES
        if applying_gdn16:
            sites.insert(sites.index("successor.layer16.out_effective") + 1, "gdn16.out_canonical")
    if block19:
        offset = sites.index("exit.18") + 1
        sites[offset:offset] = BLOCK19_DECODE_SITES[:-2]
        offset = sites.index("exit.19") + 1
        sites[offset:offset] = BLOCK19_DECODE_SITES[-2:]
        if applying_qsa19:
            sites.insert(sites.index("qsa19.out_local") + 1, "qsa19.out_effective")
    if block22:
        offset = sites.index("exit.21") + 1
        sites[offset:offset] = block22_sites[:-2]
        offset = sites.index("exit.22") + 1
        sites[offset:offset] = block22_sites[-2:]
    if carry20_21:
        sites.extend(carry_sites)
    if block23_24:
        sites.extend(block23_24_sites)
    if tail_carry:
        sites.extend(TAIL_CARRY_DECODE_SITES)
    if capture31:
        sites.extend(block31_sites)
    if applying_head:
        sites.append("head.effective")
    for placement, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        observed = read(root / f"qkv-causal-{placement}.json")
        reference = certificate["ranks"]["0"]["reference_sha256"]
        if (observed["position"], observed["rank"], observed["rows"], observed["index"],
            observed["effective_sha256"], observed["peer_rows_exact"]) != (position, 0, rows, 0, reference, True):
            raise ValueError("Canonical per-placement receipt differs from the scoped certificate")
        receipts[placement] = observed
        traces[placement] = {}
        gdn16_receipts[placement] = {}
        qsa15_receipts[placement] = {}
        hc_routes[placement] = {}
        hc_receipts[placement] = {}
        gdn4_receipts[placement] = {}
        for rank in (0, 1):
            key = str(rank)
            boundaries = {}
            for kind in ("first-decode", "first-decode-head"):
                capture = read(root / f"{prefix}{kind}-rank-{rank}.json")
                if (capture["rank"], capture["history_sha256"], capture["position"],
                    capture["native_rows"], capture["index"]) != (rank, mixed["history_sha256"], position, rows, 0):
                    raise ValueError("Trace lost sealed focal row identity")
                if hc10 and kind == "first-decode":
                    route = capture.get("hc10_route")
                    if route not in ("fused", "decomposed"):
                        raise ValueError("Missing HC10 dispatch route")
                    hc_routes[placement][key] = route
                boundaries.update(capture["boundaries"])
            expected = set(sites)
            if hc10 and hc_routes[placement][key] == "fused":
                expected.difference_update(HC10_DECODE_SITES)
            if set(boundaries) != expected:
                raise ValueError("Incomplete canonical decoder trace")
            frozen = decoder["rank_results"][key]["captures"][placement]
            block = block3["rank_results"][key]["captures"][placement]
            if (any(boundaries[site] != frozen[site] for site in predecessor)
                    or boundaries["layer3.attention_input"] != block["layer3.attention_input"]
                    or boundaries["qsa.raw-qkv"] != block["qsa.raw-qkv"]
                    or boundaries["qsa.effective-qkv"]["sha256"] != certificate["ranks"][key]["reference_sha256"]):
                raise ValueError("Canonical trace changed an upstream boundary or missed the QKV reference")
            if applying_gdn4:
                receipt = read(root / f"qkvz-causal-{placement}-rank-{rank}.json")
                cell = gdn4["ranks"][key]
                prior = previous["block4_boundaries"][placement][key]
                affected = cell["reference_changed_indices"]
                solo_indices, grouped_indices = set(affected["solo"]), set(affected["grouped"])
                applied = sorted((solo_indices ^ grouped_indices) & set(affected[placement]))
                retained = sorted(solo_indices & grouped_indices)
                if (gdn4["position"] != position
                        or (receipt["rank"], receipt["position"], receipt["rows"], receipt["index"]) != (
                            rank, position, rows, 0)
                        or receipt["applied"] != applied or receipt["retained"] != retained
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != boundaries["gdn4.qkvz_replayed"]["sha256"]
                        or boundaries["gdn4.qkvz_raw"]["sha256"] != cell["stock_sha256"][placement]
                        or any(boundaries[site] != prior[site] for site in
                               ("layer4.attention_input", "gdn4.qkvz_raw"))):
                    raise ValueError("GDN QKVZ intervention changed the certified operation scope")
                gdn4_receipts[placement][key] = receipt
            if applying_hc10:
                receipt = read(root / f"hc10-causal-{placement}-rank-{rank}.json")
                cell = hc_certificate["projections"]["down"]["ranks"][key]
                prior = hc_causal_frontier["hc10_boundaries"][placement][key]
                if (hc_routes[placement][key] != "decomposed"
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"]) != (
                            position, rank, rows, 0)
                        or receipt["applied"] != cell["stock_vs_reference_indices"][placement]
                        or not receipt["injection_and_peers_exact"]
                        or receipt["effective_sha256"] != cell["reference_sha256"]
                        or boundaries["layer10.hc_mix.down_effective"]["sha256"] != cell["reference_sha256"]
                        or any(boundaries[site] != prior[site] for site in
                               ("layer10.hc_mix.norm", "layer10.hc_mix.down_packed"))):
                    raise ValueError("HC10 correction lost its authenticated coordinate or route")
                hc_receipts[placement][key] = receipt
            if applying_qsa15:
                receipt = read(root / f"qsa15-out-causal-{placement}-rank-{rank}.json")
                cell = qsa15_out_certificate["ranks"][key]
                if (qsa15_out_certificate["position"] != position
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"]) != (
                            position, rank, rows, 0)
                        or receipt["applied"] != cell["stock_vs_reference_indices"][placement]
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["reference_sha256"]
                        or boundaries["qsa15.out_effective"]["sha256"] != cell["reference_sha256"]
                        or boundaries["qsa15.out_local"]["sha256"] != cell["stock_output_sha256"][placement]
                        or boundaries["qsa15.projection-input"]["sha256"] != cell["input_sha256"]):
                    raise ValueError("QSA15 correction escaped its authenticated local projection")
                qsa15_receipts[placement][key] = receipt
            if applying_gdn16:
                receipt = read(root / f"gdn16-out-causal-{placement}-rank-{rank}.json")
                cell = gdn16_certificate["ranks"][key]
                prior = gdn16_frontier["block16_boundaries"][placement][key]
                plan = cell["stock_vs_reference_indices"]
                shared = set(plan["solo"]) & set(plan["grouped"])
                through_local = BLOCK16_DECODE_SITES[:BLOCK16_DECODE_SITES.index("gdn16.out_reduced")]
                if (gdn16_certificate["position"] != position
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"]) != (
                            position, rank, rows, 0)
                        or receipt["applied"] != sorted(set(plan[placement]) - shared)
                        or receipt["retained"] != sorted(shared) or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != boundaries["gdn16.out_canonical"]["sha256"]
                        or receipt["effective_sha256"] != cell["stock_output_sha256"]["solo"]
                        or boundaries["gdn16.out_local"]["sha256"] != cell["stock_output_sha256"][placement]
                        or boundaries["gdn16.normalized"]["sha256"] != cell["input_sha256"]
                        or any(boundaries[site] != prior[site] for site in through_local)):
                    raise ValueError("The GDN16 correction escaped the certified coordinates")
                gdn16_receipts[placement][key] = receipt
            if applying_qsa19:
                receipt = read(root / f"qsa19-out-causal-{placement}-rank-{rank}.json")
                cell = qsa19_certificate["ranks"][key]
                prior = qsa19_baseline["block19_boundaries"][placement][key]
                upstream = BLOCK19_DECODE_SITES[:BLOCK19_DECODE_SITES.index("qsa19.out_reduced")]
                if (qsa19_certificate["position"] != position
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != ([793] if placement == "grouped" and rank == 1 else [])
                        or receipt["retained"] != ([469] if rank == 1 else [])
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["stock_output_sha256"]["solo"]
                        or receipt["effective_sha256"] != boundaries["qsa19.out_effective"]["sha256"]
                        or any(boundaries[site] != prior[site] for site in upstream)):
                    raise ValueError("Block 19 intervention escaped the frozen projection")
                qsa19_receipts[placement][key] = receipt
            if applying_gdn21:
                receipt = read(root / f"gdn21-qkvz-causal-{placement}-rank-{rank}.json")
                cell = gdn21_certificate["ranks"][key]
                prior = gdn21_baseline["carry20_21_boundaries"][placement][key]
                upstream = ("layer21.input", "layer21.attention_input", *BLOCK20_21_RAW_SITES,
                            "carry.20.residual", "carry.20.injection")
                if (gdn21_certificate["position"] != position
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != ([18, 1048, 2252, 3617, 5952]
                                                   if placement == "grouped" and rank == 0 else [])
                        or receipt["retained"] != ([1226] if rank == 0 else [])
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["stock_output_sha256"]["solo"]
                        or receipt["effective_sha256"] != boundaries["gdn21.qkvz_canonical"]["sha256"]
                        or any(boundaries[site] != prior[site] for site in upstream)):
                    raise ValueError("Block 21 correction escaped the certified operands")
                gdn21_receipts[placement][key] = receipt
            if applying_gdn22:
                receipt = read(root / f"gdn22-qkvz-causal-{placement}-rank-{rank}.json")
                cell = gdn22_certificate["ranks"][key]
                prior = gdn22_baseline["block22_boundaries"][placement][key]
                expected = ([[677, 926, 4077], [3246]][rank] if placement == "grouped" else [])
                upstream = (*BLOCK22_DECODE_SITES[:7], BLOCK22_RAW_SITE)
                if (gdn22_certificate["position"] != position
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != expected or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["stock_output_sha256"]["solo"]
                        or receipt["effective_sha256"] != boundaries["gdn22.qkvz_stock_solo"]["sha256"]
                        or any(boundaries[site] != prior[site] for site in upstream)):
                    raise ValueError("Block 22 intervention escaped the frozen stock solo contract")
                gdn22_receipts[placement][key] = receipt
            if applying_gdn22_out:
                receipt = read(root / f"gdn22-out-causal-{placement}-rank-{rank}.json")
                cell = gdn22_out_certificate["ranks"][key]
                prior = gdn22_out_baseline["block22_boundaries"][placement][key]
                expected = ([[1263, 1758], [466]][rank] if placement == "grouped" else [])
                upstream = (*BLOCK22_DECODE_SITES[:BLOCK22_DECODE_SITES.index("gdn22.out_reduced")],
                            BLOCK22_RAW_SITE, "gdn22.qkvz_stock_solo")
                if (gdn22_out_certificate["position"] != position or not cell["same_input"]
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != expected or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["reference_sha256"]
                        or receipt["effective_sha256"] != boundaries["gdn22.out_canonical"]["sha256"]
                        or any(boundaries[site] != prior[site] for site in upstream)):
                    raise ValueError("Block 22 output correction escaped the matched projection contract")
                gdn22_out_receipts[placement][key] = receipt
            if applying_gdn24:
                receipt = read(root / f"gdn24-qkvz-causal-{placement}-rank-{rank}.json")
                cell = gdn24_certificate["ranks"][key]
                prior = gdn24_baseline["block23_24_boundaries"][placement][key]
                upstream = (*BLOCK23_24_DECODE_SITES[:16], BLOCK24_RAW_SITE)
                if (gdn24_certificate["position"] != position or not cell["same_input"]
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != ([5456] if placement == "grouped" and rank == 0 else [])
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["reference_sha256"]
                        or receipt["effective_sha256"] != boundaries["gdn24.qkvz_canonical"]["sha256"]
                        or any(boundaries[site] != prior[site] for site in upstream)):
                    raise ValueError("Block 24 intervention escaped its certified Z coordinate")
                gdn24_receipts[placement][key] = receipt
            if applying_qsa31:
                receipt = read(root / f"qsa31-causal-{placement}-rank-{rank}.json")
                cell = qsa31_certificate["ranks"][key]
                prior = qsa31_baseline["block31_boundaries"][placement][key]
                if (qsa31_certificate["position"] != position or not cell["same_input"]
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["applied"] != ([[3666], [1627]][rank] if placement == "grouped" else [])
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["stock_output_sha256"]["solo"]
                        or receipt["effective_sha256"] != boundaries["qsa31.qkv_stock_solo"]["sha256"]
                        or any(boundaries[site] != prior[site]
                               for site in ("layer31.attention_input", "qsa31.raw-qkv"))):
                    raise ValueError("Block 31 replay escaped the frozen stock solo coordinates")
                qsa31_receipts[placement][key] = receipt
            if applying_head:
                receipt = read(root / f"head-stock-solo-{placement}-rank-{rank}.json")
                cell = head_certificate["ranks"][key]
                stock = cell["solo" if placement == "solo" else "mixed"]
                if (head_certificate["position"] != position or not head_certificate["rank_assembly_matches_raw_logits"]
                        or (receipt["position"], receipt["rank"], receipt["rows"], receipt["index"])
                        != (position, rank, rows, 0)
                        or receipt["changed"] != (cell["stock_words_different"] if placement == "grouped" else 0)
                        or not receipt["peer_rows_exact"]
                        or receipt["effective_sha256"] != cell["solo"]["stock_sha256"]
                        or boundaries["head.input"]["sha256"] != cell["input_sha256"]
                        or boundaries["head.local"]["sha256"] != stock["stock_sha256"]
                        or boundaries["head.effective"]["sha256"] != receipt["effective_sha256"]):
                    raise ValueError("Vocabulary replay escaped the certified rank and focal row")
                head_receipts[placement][key] = receipt
            traces[placement][key] = boundaries
    unequal = {
        rank: [site for site in sites if site in traces["solo"][rank] and site in traces["grouped"][rank]
               and traces["solo"][rank][site] != traces["grouped"][rank][site]]
        for rank in traces["solo"]
    }
    differences = [a["position"] for a, b in zip(solo["rows"], grouped["rows"], strict=True)
                   if a["sha256"] != b["sha256"]]
    focal_hashes = {name: {str(row["position"]): row["sha256"] for row in arm["rows"]}
                    for name, arm in (("solo", solo), ("grouped", grouped))}
    if applying_gdn4:
        if (any("gdn4.qkvz_replayed" in values for values in unequal.values())
                or any(site in values for values in unequal.values()
                       for site in ("exit.03", "layer4.attention_input"))
                or previous["receipts"] != receipts):
            raise ValueError("Block 4 substitution did not preserve the established QKV frontier")
    elif previous is not None:
        if (previous["focal_logit_sha256"] != focal_hashes or previous["receipts"] != receipts or previous["focal_logit_differences"] != differences
                or any([site for site in unequal[rank] if site not in BLOCK4_DECODE_SITES]
                       != previous["remaining_boundaries"][rank] for rank in unequal)):
            raise ValueError("Block 4 observer changed the prior causal result")
    if block10:
        if ((not applying_hc10 and frontier["focal_logit_sha256"] != focal_hashes) or frontier["receipts"] != receipts
                or frontier["gdn4_receipts"] != gdn4_receipts
                or (not applying_hc10 and any([site for site in unequal[rank] if site not in (*BLOCK10_DECODE_SITES, *BLOCK10_HC_SITES, *CARRY_DECODE_SITES, *HC10_DECODE_SITES)]
                       != frontier["remaining_boundaries"][rank] for rank in unequal))
                or any({site: cells[site] for site in BLOCK4_DECODE_SITES}
                       != frontier["block4_boundaries"][placement][rank]
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 10 observer changed the prior causal result")
    if applying_hc10:
        prior_sites = sites[:sites.index("layer10.hc_mix.down_packed") + 1]
        if any(cells[site] != hc_causal_frontier["carry_boundaries"][placement][rank][site]
               for placement, ranks in traces.items() for rank, cells in ranks.items()
               for site in prior_sites if site in (*CARRY_DECODE_SITES, *BLOCK10_HC_SITES)):
            raise ValueError("The HC10 intervention changed an incoming carry")
        if any(cells[site] != hc_causal_frontier["block10_boundaries"][placement][rank][site]
               for placement, ranks in traces.items() for rank, cells in ranks.items()
               for site in prior_sites if site in BLOCK10_DECODE_SITES):
            raise ValueError("The HC10 intervention changed a prior GDN/attention boundary")
        if any("layer10.hc_mix.down_effective" in values for values in unequal.values()):
            raise ValueError("HC10 correction did not close the effective down projection")
    if carry and not applying_hc10:
        carry_sites = {*CARRY_DECODE_SITES, *BLOCK10_HC_SITES, *HC10_DECODE_SITES}
        if (carry_frontier["focal_logit_sha256"] != focal_hashes
                or any([site for site in unequal[rank] if site not in carry_sites]
                       != carry_frontier["remaining_boundaries"][rank] for rank in unequal)
                or any({site: cells[site] for site in BLOCK10_DECODE_SITES}
                       != carry_frontier["block10_boundaries"][placement][rank]
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Carry observer changed the Block 10 control")
    if hc10 and not applying_hc10:
        if (hc_frontier["focal_logit_sha256"] != focal_hashes
                or any([site for site in unequal[rank] if site not in HC10_DECODE_SITES]
                       != hc_frontier["remaining_boundaries"][rank] for rank in unequal)
                or any({site: cells[site] for site in (*CARRY_DECODE_SITES, *BLOCK10_HC_SITES)}
                       != hc_frontier["carry_boundaries"][placement][rank]
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("HC observer changed the carry control")
    if block15:
        added = {*BLOCK15_DECODE_SITES, *LATE_CARRY_DECODE_SITES, *QSA15_OUT_DECODE_SITES}
        if ((not applying_qsa15 and block15_frontier["focal_logit_sha256"] != focal_hashes)
                or block15_frontier["hc10_receipts"] != hc_receipts
                or (not applying_qsa15 and any([site for site in unequal[rank] if site not in added]
                      != block15_frontier["remaining_boundaries"][rank] for rank in unequal))
                or any({site: cells[site] for site in HC10_DECODE_SITES}
                       != {site: block15_frontier["hc10_boundaries"][placement][rank][site]
                           for site in HC10_DECODE_SITES}
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 15 observer changed the three-intervention control")
    if applying_qsa15:
        prior_sites = (*LATE_CARRY_DECODE_SITES[:8], *BLOCK15_DECODE_SITES[:7], "qsa15.out_local")
        if (not frozen_solo(focal_hashes["solo"], qsa15_out_frontier["focal_logit_sha256"]["solo"])
                or any(cells[site] != qsa15_out_frontier["block15_boundaries"][placement][rank][site]
                       for placement, ranks in traces.items() for rank, cells in ranks.items()
                       for site in prior_sites)
                or any(cells["qsa15.out_reduced"] != cells["qsa15.projection-output"]
                       for ranks in traces.values() for cells in ranks.values())
                or any("qsa15.out_effective" in values for values in unequal.values())):
            raise ValueError("The QSA15 correction did not preserve its upstream and solo controls")
    elif qsa15_out:
        if (qsa15_out_frontier["focal_logit_sha256"] != focal_hashes
                or any([site for site in unequal[rank] if site not in QSA15_OUT_DECODE_SITES]
                       != qsa15_out_frontier["remaining_boundaries"][rank] for rank in unequal)
                or any({site: cells[site] for site in (*LATE_CARRY_DECODE_SITES, *BLOCK15_DECODE_SITES)}
                       != qsa15_out_frontier["block15_boundaries"][placement][rank]
                       or cells["qsa15.out_reduced"] != cells["qsa15.projection-output"]
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("The projection tap changed the frozen Block 15 boundary")
    if block17 and not applying_gdn16:
        added = {*BLOCK17_DECODE_SITES, *BLOCK17_CARRY_SITES, *BLOCK16_DECODE_SITES}
        if (block17_frontier["focal_logit_sha256"] != focal_hashes
                or block17_frontier["qsa15_receipts"] != qsa15_receipts
                or any([site for site in unequal[rank] if site not in added]
                       != block17_frontier["remaining_boundaries"][rank] for rank in unequal)
                or any(any(cells[site] != frozen for site, frozen in
                           block17_frontier["block15_boundaries"][placement][rank].items())
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 17 observer changed a frozen Block 15 control")
    if block16 and not applying_gdn16:
        if (block16_frontier["focal_logit_sha256"] != focal_hashes
                or any([site for site in unequal[rank] if site not in BLOCK16_DECODE_SITES]
                       != block16_frontier["remaining_boundaries"][rank] for rank in unequal)
                or any(any(cells[site] != frozen for site, frozen in
                           block16_frontier["block17_boundaries"][placement][rank].items())
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 16 observer changed the prior Block 17 evidence")
    if applying_gdn16:
        if (not frozen_solo(focal_hashes["solo"], gdn16_frontier["focal_logit_sha256"]["solo"])
                or gdn16_frontier["qsa15_receipts"] != qsa15_receipts
                or any(any(cells[site] != frozen for site, frozen in
                           gdn16_frontier["block15_boundaries"][placement][rank].items())
                       for placement, ranks in traces.items() for rank, cells in ranks.items())
                or any("gdn16.out_canonical" in values for values in unequal.values())):
            raise ValueError("The GDN16 correction changed an earlier frontier or the solo control")
    changed_block17_sites = set()
    if block19:
        if residual_causal:
            certificate = read(root / "gdn-packed-causal-certificate.json")
            cell, = (item for item in certificate["results"] if (item["layer"], item["rank"]) == (17, 1))
            row, = (item for item in cell["causal_rows"] if item["position"] == position)
            observed = traces["grouped"]["1"]
            if (observed["gdn17.qkv"]["sha256"] != row["reference_sha256"]
                    or observed["gdn17.qkvz_raw"] != observed["gdn17.qkvz_effective"]):
                raise ValueError("Position-49 Block 17 trace did not observe the certified effective projection")
            # These legacy tap names are downstream of the new, authenticated packed substitution.
            changed_block17_sites = {"gdn17.qkvz_raw", "gdn17.qkvz_effective", "gdn17.qkv"}
        if ((not applying_qsa19 and block19_frontier["focal_logit_sha256"] != focal_hashes)
                or (applying_qsa19 and not frozen_solo(focal_hashes["solo"], qsa19_baseline["focal_logit_sha256"]["solo"]))
                or block19_frontier["gdn16_receipts"] != gdn16_receipts
                or (not applying_qsa19 and any([site for site in unequal[rank] if site not in BLOCK19_DECODE_SITES]
                       != block19_frontier["remaining_boundaries"][rank] for rank in unequal))
                or (applying_qsa19 and any(
                    traces[placement][rank][f"exit.{layer:02d}"]["sha256"] !=
                    traces["solo" if placement == "grouped" else "grouped"][rank][f"exit.{layer:02d}"]["sha256"]
                    for placement in traces for rank in traces[placement] for layer in range(19)))
                or any(any(cells[site] != frozen for site, frozen in
                           block19_frontier["block17_boundaries"][placement][rank].items()
                           if (placement, rank) != ("grouped", "1") or site not in changed_block17_sites)
                       or cells["qsa19.out_reduced"] != cells["qsa19.projection-output"]
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 19 observer changed the preceding causal control")
    if block22 and not applying_gdn21:
        if (block22_frontier["focal_logit_sha256"] != focal_hashes
                or block22_frontier["qsa19_receipts"] != qsa19_receipts
                or any([site for site in values if site not in (*BLOCK22_DECODE_SITES, *carry_sites)]
                       != block22_frontier["remaining_boundaries"][rank]
                       for rank, values in unequal.items())
                or any(any(cells[site] != frozen for site, frozen in
                           block22_frontier["block19_boundaries"][placement][rank].items())
                       for placement, ranks in traces.items() for rank, cells in ranks.items())):
            raise ValueError("Block 22 observer changed the frozen causal controls")
    if carry20_21 and not applying_gdn21 and (
            carry20_21_frontier["focal_logit_sha256"] != focal_hashes
            or any(any(cells[site] != frozen for site, frozen in
                       carry20_21_frontier["block22_boundaries"][placement][rank].items())
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Carry observer changed the verified Block 22 frontier")
    if capture20_21 and not applying_gdn21 and (
            capture_frontier["focal_logit_sha256"] != focal_hashes
            or any({site: cells[site] for site in BLOCK20_21_CARRY_SITES}
                   != capture_frontier["carry20_21_boundaries"][placement][rank]
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Projection capture changed the verified carry trace")
    if applying_gdn21 and (
            not frozen_solo(focal_hashes["solo"], gdn21_baseline["focal_logit_sha256"]["solo"])
            or any(any(cells[site] != frozen for site, frozen in
                       gdn21_baseline["carry20_21_boundaries"]["solo"][rank].items())
                   for rank, cells in traces["solo"].items())):
        raise ValueError("Block 21 correction changed frozen solo control")
    if capture22 and not applying_gdn22 and (
            gdn22_frontier["focal_logit_sha256"] != focal_hashes
            or gdn22_frontier["gdn21_receipts"] != gdn21_receipts
            or any([site for site in values if site != BLOCK22_RAW_SITE]
                   != gdn22_frontier["remaining_boundaries"][rank] for rank, values in unequal.items())
            or any(any(cells[site] != frozen for site, frozen in
                       gdn22_frontier["block22_boundaries"][placement][rank].items())
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Block 22 operand capture changed the verified causal frontier")
    if applying_gdn22 and (
            not frozen_solo(focal_hashes["solo"], gdn22_baseline["focal_logit_sha256"]["solo"])
            or gdn22_baseline["gdn21_receipts"] != gdn21_receipts
            or any(any(cells[site] != frozen for site, frozen in
                       gdn22_baseline["block22_boundaries"]["solo"][rank].items())
                   for rank, cells in traces["solo"].items())):
        raise ValueError("Block 22 substitution changed frozen solo or the Block 21 receipts")
    if applying_gdn22_out and (
            not frozen_solo(focal_hashes["solo"], gdn22_out_baseline["focal_logit_sha256"]["solo"])
            or gdn22_out_baseline["gdn22_receipts"] != gdn22_receipts
            or any(any(cells[site] != frozen for site, frozen in
                       gdn22_out_baseline["block22_boundaries"]["solo"][rank].items())
                   for rank, cells in traces["solo"].items())):
        raise ValueError("Block 22 output correction changed solo or its QKVZ receipts")
    if block23_24 and not applying_gdn24 and (
            block23_24_frontier["focal_logit_sha256"] != focal_hashes
            or block23_24_frontier["gdn22_out_receipts"] != gdn22_out_receipts
            or any([site for site in values if site not in block23_24_sites]
                   != block23_24_frontier["remaining_boundaries"][rank] for rank, values in unequal.items())
            or any(any(cells[site] != frozen for site, frozen in
                       block23_24_frontier["block22_boundaries"][placement][rank].items())
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Block 23/24 trace changed the verified Block 22 frontier")
    if capture24 and not applying_gdn24 and (
            gdn24_frontier["focal_logit_sha256"] != focal_hashes
            or any(any(cells[site] != frozen for site, frozen in
                       gdn24_frontier["block23_24_boundaries"][placement][rank].items())
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Block 24 operand capture changed the verified Blocks 23/24 trace")
    if applying_gdn24 and (
            not frozen_solo(focal_hashes["solo"], gdn24_baseline["focal_logit_sha256"]["solo"])
            or gdn24_baseline["gdn22_out_receipts"] != gdn22_out_receipts
            or any(any(cells[site] != frozen for site, frozen in
                       gdn24_baseline["block23_24_boundaries"]["solo"][rank].items())
                   for rank, cells in traces["solo"].items())):
        raise ValueError("Block 24 correction changed frozen solo or Block 22 receipts")
    if tail_carry and not applying_qsa31 and (
            tail_carry_frontier["focal_logit_sha256"] != focal_hashes
            or tail_carry_frontier["gdn24_receipts"] != gdn24_receipts
            or any([site for site in values if site not in (*TAIL_CARRY_DECODE_SITES, *block31_sites)]
                   != tail_carry_frontier["remaining_boundaries"][rank] for rank, values in unequal.items())):
        raise ValueError("Tail carry trace changed the verified Block 24 intervention")
    if capture31 and not applying_qsa31 and (
            qsa31_frontier["focal_logit_sha256"] != focal_hashes
            or any(any(cells[site] != frozen for site, frozen in
                       qsa31_frontier["tail_carry_boundaries"][placement][rank].items())
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Block 31 capture changed the verified tail carry")
    if applying_qsa31 and (
            not frozen_solo(focal_hashes["solo"], qsa31_baseline["focal_logit_sha256"]["solo"])
            or qsa31_baseline["gdn24_receipts"] != gdn24_receipts
            or any(any(cells[site] != frozen for site, frozen in
                       qsa31_baseline["block31_boundaries"]["solo"][rank].items())
                   for rank, cells in traces["solo"].items())
            or any(any(cells[site] != frozen for site, frozen in
                       qsa31_baseline["tail_carry_boundaries"][placement][rank].items()
                       if not site.startswith("carry.31."))
                   for placement, ranks in traces.items() for rank, cells in ranks.items())):
        raise ValueError("Block 31 replay changed the frozen solo or incoming carry")
    if applying_head:
        expected = dict(head_baseline["focal_logit_sha256"]["grouped"])
        expected[str(position)] = head_baseline["focal_logit_sha256"]["solo"][str(position)]
        if (not frozen_solo(focal_hashes["solo"], head_baseline["focal_logit_sha256"]["solo"])
                or not frozen_prefix(focal_hashes["grouped"], expected)
                or head_baseline["qsa31_receipts"] != qsa31_receipts
                or any([site for site in sites if rank != "1" or site not in changed_block17_sites]
                       != [site for site in head_baseline["remaining_boundaries"][rank]
                           if rank != "1" or site not in changed_block17_sites]
                       for rank, sites in unequal.items())):
            raise ValueError("Vocabulary replay did not isolate the certified raw-logit row")
    window = None
    if score_window:
        if (not frozen_logits(focal_hashes, score_window_baseline["focal_logit_sha256"])
                or score_window_baseline["head_receipts"] != head_receipts):
            raise ValueError("Score-window trace changed the verified position-49 replay")
        panel = {}
        sites_by_phase = {
            "decoder": ("embedding", *(f"exit.{layer:02d}" for layer in range(40)),
                        "final.multistream", "final.sample"),
            "head": ("head.input", "head.local"),
        }
        for placement, arm, prefix, raw_name in (
            ("solo", solo, "solo-", "raw-solo.jsonl"), ("grouped", grouped, "", "raw-traced.jsonl"),
        ):
            raw_rows = {}
            for line in (root / raw_name).read_text().splitlines():
                raw_row = json.loads(line)
                if raw_row["history_sha256"] != arm["history_sha256"] or raw_row["position"] not in score_positions:
                    continue
                if raw_row["position"] in raw_rows:
                    raise ValueError("Duplicate focal raw-score position")
                raw_rows[raw_row["position"]] = raw_row
            panel[placement] = {}
            for row in arm["rows"]:
                focal_position = row["position"]
                geometry = raw_rows[focal_position]
                if geometry["sha256"] != row["sha256"] or geometry["native_rows_for_request"] != row["native_rows_for_request"]:
                    raise ValueError("Raw score geometry changed the frozen row")
                cells = {}
                for phase, expected_sites in sites_by_phase.items():
                    if early_gdn and phase == "decoder" and focal_position >= position:
                        expected_sites += EARLY_GDN_PANEL_SITES
                        if hc0_window:
                            expected_sites += ATTN_HC0_PANEL_SITES
                        if early_carry_ple:
                            expected_sites += EARLY_CARRY_PLE_PANEL_SITES
                        if qsa7_panel:
                            expected_sites += qsa7_sites
                        if gdn_family_baseline.is_file():
                            expected_sites += GDN_FAMILY_PANEL_SITES + LAYER2_CARRY_PANEL_SITES
                        if post_packed_baseline.is_file():
                            expected_sites += POST_PACKED_FRONTIER_SITES
                        if residual_frontier_baseline.is_file():
                            expected_sites += RESIDUAL_FRONTIER_SITES
                        if combined_frontier_baseline.is_file():
                            expected_sites += COMBINED_FRONTIER_SITES
                        if moe5_gdn18_baseline.is_file():
                            expected_sites += MOE5_FRONTIER_SITES + ("gdn18.qkvz_stock",)
                        if packed_followup_baseline.is_file():
                            expected_sites += SHARED5_INTERNAL_SITES
                        if shared5_gdn20_baseline.is_file():
                            expected_sites += GDN20_FRONTIER_SITES
                        if (root / "first-decode-panel-shared5-gate-up-causal").is_file():
                            expected_sites += ("shared5.gate_up_effective",)
                        if successor_outputs.is_file():
                            expected_sites += SUCCESSOR_OUTPUT_TRACE_SITES
                        if (root / "first-decode-panel-qsa23-gdn6-operands.json").is_file():
                            expected_sites += ("gdn6.qkvz_raw",)
                        if qsa23_gdn6_causal.is_file():
                            expected_sites += ("qsa23.effective_qkv_causal", "qsa23.effective_out_causal")
                        if (root / "first-decode-panel-successor-state.json").is_file():
                            expected_sites += SUCCESSOR_STATE_TRACE_SITES
                        if (root / "first-decode-panel-successor-operands.json").is_file():
                            expected_sites += ("gdn25.qkvz_raw",)
                        if (root / "first-decode-panel-qsa27-gdn21.json").is_file():
                            expected_sites += QSA27_GDN21_TRACE_SITES
                        if (root / "first-decode-panel-gdn21-gdn28.json").is_file():
                            expected_sites += GDN28_TRACE_SITES
                        if (root / "gdn28-out-causal-baseline.json").is_file():
                            expected_sites += ("gdn28.effective_out_causal",)
                        if (root / "first-decode-panel-gdn21-recurrence.json").is_file():
                            expected_sites += MOE28_TRACE_SITES
                        if (root / "first-decode-panel-moe28-operators.json").is_file():
                            expected_sites += MOE28_OPERATOR_SITES
                        if (root / "shared28-gate-up-causal-baseline.json").is_file():
                            expected_sites += ("mlp28.shared_gate_up_effective",)
                        if (root / "first-decode-panel-gdn30-operators.json").is_file():
                            expected_sites += GDN30_TRACE_SITES
                        if (root / "gdn30-causal-baseline.json").is_file():
                            expected_sites += ("gdn30.effective_qkvz_causal", "gdn30.effective_out_causal")
                        for layer in (30, 35, 36):
                            if (root / f"first-decode-panel-moe{layer}-operators.json").is_file():
                                expected_sites += grouped_moe_sites(layer)
                        for layer in (31, 35):
                            if (root / f"first-decode-panel-qsa{layer}-operators.json").is_file():
                                expected_sites += grouped_qsa_sites(layer)
                        if (root / "first-decode-panel-hc35-operators.json").is_file():
                            expected_sites += HC35_GROUPED_SITES
                        if (root / "first-decode-panel-hc35-packed.json").is_file():
                            expected_sites += ("layer35.mlp_hc_down_packed",)
                        if (root / "hc35-packed-causal-baseline.json").is_file():
                            expected_sites += ("layer35.mlp_hc_down_effective",)
                        if (root / "first-decode-panel-block39-operators.json").is_file():
                            expected_sites += grouped_block39_sites()
                        if (root / "first-decode-panel-attn-hc39-operators.json").is_file():
                            expected_sites += ATTN_HC39_GROUPED_SITES
                        if (root / "first-decode-panel-tail-residual.json").is_file():
                            expected_sites += TAIL_RESIDUAL_GROUPED_SITES
                        if (root / "first-decode-panel-block38-residual.json").is_file():
                            expected_sites += BLOCK38_RESIDUAL_SITES
                        if (root / "first-decode-panel-block36-successor.json").is_file():
                            expected_sites += BLOCK36_SUCCESSOR_SITES
                        if (root / "gdn36-successor-output-baseline.json").is_file():
                            expected_sites += ("gdn36.successor_out_effective",)
                        if (root / "shared36-gate-up-causal-baseline.json").is_file():
                            expected_sites += ("mlp36.shared_gate_up_effective",)
                        if (root / "first-decode-panel-block21-successor-operators.json").is_file():
                            expected_sites += block21_successor_sites()
                        if (root / "shared21-gate-up-causal-baseline.json").is_file():
                            expected_sites += ("mlp21.shared_gate_up_effective",)
                        if (root / "gdn25-successor-z-baseline.json").is_file():
                            expected_sites += ("gdn25.successor_z_effective",)
                        if (root / "gdn28-successor-packed-baseline.json").is_file():
                            expected_sites += ("gdn28.successor_packed_effective",)
                        if (root / "qsa31-successor-causal-baseline.json").is_file():
                            expected_sites += ("qsa31.successor_packed_effective",)
                        if (root / "qsa39-successor-causal-baseline.json").is_file():
                            expected_sites += ("qsa39.successor_packed_effective",)
                        if (root / "gdn38-output-causal-baseline.json").is_file():
                            expected_sites += ("gdn38.out_effective",)
                        if (root / "qsa31-packed-causal-baseline.json").is_file():
                            expected_sites += ("qsa31.effective_qkv_causal",)
                        if (root / "shared30-gate-up-causal-baseline.json").is_file():
                            expected_sites += ("mlp30.shared_gate_up_effective",)
                        if (root / "later-projections-causal-baseline.json").is_file():
                            expected_sites += ("qsa27.effective_qkv_causal", "qsa27.effective_out_causal",
                                               "gdn21.effective_qkvz_causal")
                        if (root / "successor-projections-causal-baseline.json").is_file():
                            expected_sites += ("qsa19.effective_qkv_causal", "qsa19.effective_out_causal",
                                               "gdn25.effective_qkvz_causal")
                        if gdn17_out_baseline.is_file():
                            expected_sites += ("gdn17.out_pos51_effective",)
                    for rank in (0, 1):
                        meta = read(root / f"{prefix}first-decode-panel-{phase}-position-{focal_position}-rank-{rank}.json")
                        if (meta["history_sha256"] != arm["history_sha256"] or meta["rank"] != rank
                                or meta["position"] != focal_position
                                or meta["request_rows"] != row["native_rows_for_request"]
                                or not 0 <= meta["index"] < meta["native_rows"]
                                or set(meta["boundaries"]) != set(expected_sites)
                                or (phase == "head" and (meta["native_rows"], meta["index"])
                                    != (geometry["native_batch_rows"], geometry["native_row_index"]))):
                            raise ValueError("Score-window boundary lost its native score-row identity")
                        cells.setdefault(str(rank), {}).update(meta["boundaries"])
                panel[placement][focal_position] = cells
        for placement, ranks in traces.items():
            for rank, cells in ranks.items():
                if any(cells[site] != frozen for site, frozen in panel[placement][position][rank].items()
                       if site in (*sites_by_phase["decoder"], *sites_by_phase["head"])):
                    raise ValueError("Score-window position 49 no longer matches the single-row trace")
        ordered = (*sites_by_phase["decoder"], *sites_by_phase["head"])
        window = {focal_position: {
            "full_logits_exact": focal_hashes["solo"][str(focal_position)]
                                 == focal_hashes["grouped"][str(focal_position)],
            "different_boundaries": {
                rank: [site for site in ordered
                       if panel["solo"][focal_position][rank][site] != panel["grouped"][focal_position][rank][site]]
                for rank in ("0", "1")
            },
        } for focal_position in score_positions}
        if early_gdn:
            if not frozen_prefix(window, early_gdn_baseline["score_window"]):
                raise ValueError("Early GDN taps changed the frozen score window")
            for pos in score_positions:
                if pos < position:
                    continue
                window[pos]["different_early_gdn_boundaries"] = {
                    rank: [site for site in EARLY_GDN_PANEL_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    state_entries = None
    if gdn_state:
        if not frozen_prefix(window, gdn_state_baseline["score_window"]):
            raise ValueError("State entry capture changed the detailed decoder boundary hashes")
        if any(row["native_rows_for_request"] != 4 for row in solo["rows"] if row["position"] >= position):
            raise ValueError("State capture requires the sealed four-row verifier spans")
        state_entries = {}
        for wave in range(position, score_positions[-1] + 1, 4):
            states = {}
            for placement, prefix in (("solo", "solo-"), ("grouped", "")):
                states[placement] = {}
                for rank in (0, 1):
                    receipt = read(root / f"{prefix}first-decode-panel-gdn-state-position-{wave}-rank-{rank}.json")
                    if ((receipt["position"], receipt["rank"], receipt["history_sha256"])
                            != (wave, rank, mixed["history_sha256"]) or set(receipt["layers"]) != {"0", "2"}):
                        raise ValueError("GDN state receipt lost the frozen owner or layer")
                    states[placement][rank] = receipt["layers"]
            state_entries[wave] = {
                "states": states,
                "comparisons": {
                    rank: {layer: {
                        field: states["solo"][rank][layer][field] == states["grouped"][rank][layer][field]
                        for field in ("accepted", "history_window", "convolution", "recurrent")
                    } for layer in ("0", "2")} for rank in (0, 1)
                },
            }
    if hc0_window:
        comparisons = {str(pos): {str(rank): cell for rank, cell in entry["comparisons"].items()}
                       for pos, entry in state_entries.items()}
        frozen_comparisons = {pos: entry["comparisons"]
                              for pos, entry in hc0_window_baseline["gdn_state_entries"].items()}
        if (not frozen_prefix(window, hc0_window_baseline["score_window"])
                or any(comparison != frozen_comparisons[pos] for pos, comparison in comparisons.items()
                       if first_changed_position is None or int(pos) <= first_changed_position)):
            raise ValueError("Block 0 HyperConnection observer changed frozen state or hashes")
        for pos in score_positions:
            if pos < position:
                continue
            window[pos]["different_hc0_boundaries"] = {
                rank: [site for site in ATTN_HC0_PANEL_SITES
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    operand_fingerprints = None
    if hc0_operands:
        if not frozen_prefix(window, hc0_operand_baseline["score_window"]):
            raise ValueError("Block 0 operands changed the frozen HyperConnection trace")
        operand_fingerprints = {
            pos: {arm: {rank: {site: sites[site] for site in ATTN_HC0_PANEL_SITES}
                        for rank, sites in placements[pos].items()}
                  for arm, placements in panel.items()}
            for pos in HC0_OPERAND_POSITIONS
        }
    hc0_causal_receipts = None
    if applying_hc0:
        if (hc0_causal_certificate["run"] != hc0_causal_baseline["run"]
                or hc0_causal_baseline["score_window"] != hc0_operand_baseline["score_window"]):
            raise ValueError("Block 0 intervention certificate belongs to another operand panel")
        hc0_causal_receipts = {"solo": {}, "grouped": {}}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            for rank in ("0", "1"):
                cell = hc0_causal_certificate["positions"]["53"][rank]["down"]
                actual = operand_fingerprints[53][arm][rank]
                report = read(root / f"{prefix}first-decode-panel-hc0-causal-rank-{rank}.json")
                if ((report["position"], report["rank"], report["rows"], report["index"])
                        != (53, int(rank), rows, 0)
                        or report["coordinates"] != ([85] if arm == "grouped" else [])
                        or not report["peer_rows_exact"]
                        or report["effective_sha256"] != cell["reference_sha256"][arm]
                        or actual["successor.layer0.hc_norm"]["sha256"] != cell["input_sha256"][arm]
                        or actual["successor.layer0.hc_packed"]["sha256"] != cell["stock_sha256"][arm]):
                    raise ValueError("Block 0 causal replay escaped the certified packed projection")
                hc0_causal_receipts[arm][rank] = report
    if early_carry_ple:
        baseline_entries = early_carry_ple_baseline["gdn_state_entries"]
        comparisons = {str(pos): {str(rank): cell for rank, cell in entry["comparisons"].items()}
                       for pos, entry in state_entries.items()}
        if ((not applying_ple and early_carry_ple_baseline["focal_logit_sha256"] != focal_hashes)
                or early_carry_ple_baseline["hc0_causal_receipts"] != hc0_causal_receipts
                or (not applying_ple and early_carry_ple_baseline["score_window"]
                    != {str(pos): cell for pos, cell in window.items()})
                or any(comparison != baseline_entries[pos]["comparisons"] for pos, comparison in comparisons.items()
                       if not applying_ple or int(pos) < 50)):
            raise ValueError("Early carry and PLE observation changed the verified Block 0 experiment")
        for pos in score_positions:
            if pos < position:
                continue
            window[pos]["different_early_carry_ple_boundaries"] = {
                rank: [site for site in EARLY_CARRY_PLE_PANEL_SITES
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    ple_operand_fingerprints = None
    if ple_operands:
        if not early_carry_ple:
            raise ValueError("PLE operand capture requires the verified early carry trace")
        ple_operand_fingerprints = {
            pos: {arm: {rank: {site: sites[site] for site in ("ple1.embedding", "ple1.packed_kv")}
                        for rank, sites in placements[pos].items()}
                  for arm, placements in panel.items()}
            for pos in score_positions if pos >= position
        }
    ple_causal_receipts = None
    if applying_ple:
        verified = {str(pos): cells for pos, cells in ple_operand_fingerprints.items()}
        if (ple_causal_certificate["run"] != ple_causal_baseline["run"]
                or not ple_causal_certificate["identical_focal_operands"]
                or not frozen_logits(focal_hashes, ple_causal_baseline["focal_logit_sha256"])
                or not frozen_prefix(window, ple_causal_baseline["score_window"])
                or verified != ple_causal_baseline["ple_operand_fingerprints"]):
            raise ValueError("PLE causal replay changed upstream operands or the frozen prefix")
        ple_causal_receipts = {}
        for pos in range(50, 64):
            ple_causal_receipts[pos] = {}
            for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
                ple_causal_receipts[pos][arm] = {}
                for rank in ("0", "1"):
                    cell = ple_causal_certificate["ranks"][rank]["positions"][str(pos)]
                    report = read(root / f"{prefix}first-decode-panel-ple-causal-position-{pos}-rank-{rank}.json")
                    if ((report["position"], report["rank"], report["rows"], report["index"])
                            != (pos, int(rank), rows, (pos - 49) % 4)
                            or report["changed"] != (sum(cell["stock_placement_difference"]) if arm == "grouped" else 0)
                            or report["effective_sha256"] != cell["stock_sha256"]["solo"]):
                        raise ValueError("PLE causal receipt changed the certified row or stock-solo value")
                    ple_causal_receipts[pos][arm][rank] = report
    if qsa7_panel:
        if (not applying_ple
                or (not qsa7_causal and focal_hashes != ple_causal_baseline["focal_logit_sha256"])):
            raise ValueError("QSA7 observation changed frozen PLE causal logits")
        for pos in score_positions:
            if pos < position:
                continue
            window[pos]["different_qsa7_boundaries"] = {
                rank: [site for site in qsa7_sites
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    if QSA7_LOCAL_PANEL_SITES[0] in qsa7_sites:
        local, effective = QSA7_LOCAL_PANEL_SITES
        for pos in score_positions:
            if pos >= position:
                window[pos]["qsa7_local_hook_exact"] = {
                    arm: {rank: panel[arm][pos][rank][local] == panel[arm][pos][rank][effective]
                          for rank in ("0", "1")}
                    for arm in ("solo", "grouped")
                }
    qsa7_causal_receipts = None
    if qsa7_causal:
        if QSA7_LOCAL_PANEL_SITES[0] not in qsa7_sites:
            raise ValueError("QSA7 causal replay requires pre-reduction observation")
        cert = read(root / "qsa7-causal-certificate.json")
        qsa7_causal_receipts = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            qsa7_causal_receipts[arm] = {}
            for rank in ("0", "1"):
                cell = cert["ranks"][rank]
                report = read(root / f"{prefix}first-decode-panel-qsa7-causal-position-50-rank-{rank}.json")
                observed = panel[arm][50][rank]
                if (report != dict(position=50, rank=int(rank), rows=rows, index=1,
                                   coordinates=cell["stock_vs_reference_indices"][arm],
                                   effective_sha256=cell["reference_sha256"], peer_rows_exact=True)
                        or observed["qsa7.projection-input"]["sha256"] != cell["input_sha256"]
                        or observed["qsa7.out_local"]["sha256"] != cell["stock_output_sha256"][arm]
                        or observed["qsa7.out_effective"]["sha256"] != cell["reference_sha256"]):
                    raise ValueError("QSA7 causal receipt escaped the certified three-word intervention")
                qsa7_causal_receipts[arm][rank] = report
    if gdn_family_baseline.is_file():
        expected = read(gdn_family_baseline)
        frozen = expected["focal_logit_sha256"]
        window_exact = (frozen_prefix(window, expected["score_window"]) if packed_causal else
                        window == {int(pos): cell for pos, cell in expected["score_window"].items()})
        logits_exact = frozen_logits(focal_hashes, frozen) if packed_causal else focal_hashes == frozen
        if not qsa7_causal or not logits_exact or not window_exact:
            raise ValueError("GDN family observation changed the frozen QSA7 causal panel")
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_gdn_family_boundaries"] = {
                    rank: [site for site in LAYER2_CARRY_PANEL_SITES + GDN_FAMILY_PANEL_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    gdn14_entry_state = None
    if (root / "first-decode-panel-gdn14-state").is_file():
        if not gdn_family_baseline.is_file():
            raise ValueError("Block 14 entry capture requires the frozen GDN family panel")
        gdn14_entry_state = {}
        for wave, baseline in state_entries.items():
            gdn14_entry_state[wave] = {}
            for rank in (0, 1):
                arms = {}
                for arm, prefix in (("solo", "solo-"), ("grouped", "")):
                    receipt = read(root / f"{prefix}first-decode-panel-gdn14-state-position-{wave}-rank-{rank}.json")
                    state = receipt["state"]
                    geometry = baseline["states"][arm][rank]["2"]
                    if ((receipt["position"], receipt["rank"], receipt["history_sha256"])
                            != (wave, rank, mixed["history_sha256"])
                            or any(state[field] != geometry[field] for field in ("accepted", "history_window"))):
                        raise ValueError("Block 14 entry state changed its sealed watch geometry")
                    arms[arm] = state
                gdn14_entry_state[wave][rank] = dict(
                    arms=arms,
                    comparisons={name: arms["solo"][name] == arms["grouped"][name]
                                 for name in ("convolution", "recurrent")},
                )
    packed_causal_receipts = None
    if packed_causal:
        if not qsa7_causal or not gdn_family_baseline.is_file():
            raise ValueError("Packed GDN intervention requires the frozen QSA7 and GDN controls")
        packed_causal_receipts = []
        for cell in read(root / "gdn-packed-causal-certificate.json")["results"]:
            layer, rank = cell["layer"], cell["rank"]
            site = "gdn.qkv" if layer == 2 else f"gdn{layer}.qkv"
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                report = read(root / f"{prefix}first-decode-panel-gdn-packed-causal-layer-{layer}-rank-{rank}.json")
                expected_rows = [
                    dict(position=row["position"], coordinates=row["arms"][arm]["coordinates"],
                         qkv_sha256=row["reference_sha256"]) for row in cell["causal_rows"]
                ]
                if (report != dict(layer=layer, rank=rank, rows=width, arm=arm,
                                   unchanged_rows_and_z=True, positions=expected_rows)
                        or any(panel[arm][row["position"]][str(rank)][site]["sha256"] != row["qkv_sha256"]
                               for row in expected_rows)):
                    raise ValueError("Packed GDN replay failed the certified output or unselected rows gate")
                packed_causal_receipts.append(report)
    if post_packed_baseline.is_file():
        expected = read(post_packed_baseline)
        frozen = expected["focal_logit_sha256"]
        expected_window = {int(pos): cell for pos, cell in expected["score_window"].items()}
        if gdn2_producer:
            frontier_start = 50 if frontier_outputs else 51
            solo_exact = (all(value == frozen["solo"][pos] for pos, value in focal_hashes["solo"].items()
                              if int(pos) < solo_change_position) if residual_causal else focal_hashes["solo"] == frozen["solo"])
            unchanged = (solo_exact and all(value == frozen["grouped"][pos] for pos, value in focal_hashes["grouped"].items()
                                 if int(pos) < frontier_start)
                         and all(window[pos] == expected_window[pos] for pos in expected_window if pos < frontier_start))
        else:
            unchanged = focal_hashes == frozen and window == expected_window
        if not packed_causal or not unchanged:
            raise ValueError("Additional frontier observation changed the frozen joint intervention")
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_post_packed_boundaries"] = {
                    rank: [site for site in POST_PACKED_FRONTIER_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    gdn2_producer_receipts = None
    if gdn2_producer:
        if not post_packed_baseline.is_file():
            raise ValueError("Block 2 producer intervention requires the frozen frontier")
        cell = read(root / "gdn2-producer-certificate.json")
        gdn2_producer_receipts = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            report = read(root / f"{prefix}first-decode-panel-gdn2-producer-position-51-rank-1.json")
            expected = dict(position=51, rank=1, rows=rows, index=2, unchanged_rows=True,
                            coordinates=cell["stock_vs_reference_indices"][arm],
                            effective_sha256=cell["payload"]["reference_sha256"])
            if (report != expected or panel[arm][51]["1"]["gdn.out_local"]["sha256"]
                    != cell["payload"]["stock_sha256"][arm]):
                raise ValueError("Block 2 producer receipt lost its certified coordinate")
            gdn2_producer_receipts[arm] = report
    frontier_output_receipts = None
    if frontier_outputs:
        if not gdn2_producer or not post_packed_baseline.is_file():
            raise ValueError("Both frontier corrections require the authenticated producer")
        frontier_output_receipts = {}
        output_sites = ((3, 52, "qsa.out_local"), (17, 50, "gdn17.out_local"))
        if residual_causal:
            output_sites += ((5, 52, "gdn5.out_local"), (15, 51, "qsa15.out_local"))
        for layer, pos, site in output_sites:
            name = f"frontier-output-{layer}"
            cell = read(root / f"{name}-certificate.json")
            frontier_output_receipts[layer] = {}
            for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
                report = read(root / f"{prefix}first-decode-panel-{name}-position-{pos}-rank-0.json")
                expected = dict(position=pos, rank=0, rows=rows, index=pos - 49, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm],
                                effective_sha256=cell["payload"]["reference_sha256"])
                if (report != expected or panel[arm][pos]["0"][site]["sha256"]
                        != cell["payload"]["stock_sha256"][arm]):
                    raise ValueError("Output frontier escaped its certified word")
                frontier_output_receipts[layer][arm] = report
    if residual_frontier_baseline.is_file():
        expected = read(residual_frontier_baseline)
        previous = expected["focal_logit_sha256"]
        reference_window = {int(pos): cell for pos, cell in expected["score_window"].items()}
        if residual_causal:
            baseline = read(root / "residual-causal-baseline.json")
            unchanged = all(
                observed == baseline[arm][pos]
                for arm, limit in (("solo", solo_change_position), ("grouped", 50))
                for pos, observed in focal_hashes[arm].items() if int(pos) < limit
            )
            verified_49 = dict(reference_window[49])
            post_packed_49 = verified_49["different_post_packed_boundaries"]
            verified_49["different_post_packed_boundaries"] = {
                **post_packed_49, "1": [site for site in post_packed_49["1"] if site != "gdn17.qkv"],
            }
            prior_prefix = window[48] == reference_window[48] and window[49] == verified_49
        else:
            unchanged = focal_hashes == previous
            prior_prefix = window == reference_window
        if not frontier_outputs or not unchanged or not prior_prefix:
            raise ValueError("Residual frontier capture changed a frozen output control")
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_residual_frontier_boundaries"] = {
                    rank: [site for site in RESIDUAL_FRONTIER_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    def passive_frontier_matches(expected):
        expected_window = {int(pos): cell for pos, cell in expected["score_window"].items()}
        if packed_followup_baseline.is_file():
            baseline = read(packed_followup_baseline)
            return (frozen_solo_before_gdn17(focal_hashes["solo"], baseline["solo"])
                    and frozen_prefix(focal_hashes["grouped"], baseline["grouped"])
                    and frozen_prefix(window, expected["score_window"]))
        return focal_hashes == expected["focal_logit_sha256"] and window == expected_window

    if combined_frontier_baseline.is_file():
        expected = read(combined_frontier_baseline)
        if not residual_causal or not passive_frontier_matches(expected):
            raise ValueError("Combined frontier capture changed the verified residual intervention")
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_combined_frontier_boundaries"] = {
                    rank: [site for site in COMBINED_FRONTIER_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    if moe5_gdn18_baseline.is_file():
        expected = read(moe5_gdn18_baseline)
        if not combined_frontier_baseline.is_file() or not passive_frontier_matches(expected):
            raise ValueError("MoE and GDN trace changed the frozen combined panel")
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_moe5_gdn18_boundaries"] = {
                    rank: [site for site in MOE5_FRONTIER_SITES + ("gdn18.qkvz_stock",)
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    qsa15_packed_causal_receipts = None
    if packed_followup_baseline.is_file():
        expected_packed = 20 if (root / "first-decode-panel-gdn20-packed-causal").is_file() else 16
        if qsa23_gdn6_causal.is_file():
            expected_packed += 4
        if not moe5_gdn18_baseline.is_file() or len(packed_causal_receipts) != expected_packed:
            raise ValueError("Packed follow-up requires the entire guarded GDN family")
        cell = read(root / "qsa15-packed-causal-certificate.json")
        qsa15_packed_causal_receipts = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            report = read(root / f"{prefix}first-decode-panel-qsa15-packed-causal-position-51-rank-1.json")
            observed = panel[arm][51]["1"]
            if (report != dict(position=51, rank=1, rows=rows, index=2, unchanged_rows=True,
                               coordinates=cell["stock_vs_reference_indices"][arm],
                               effective_sha256=cell["payload"]["reference_sha256"])
                    or observed["qsa15.raw-qkv"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or observed["qsa15.effective-qkv"]["sha256"] != cell["payload"]["reference_sha256"]):
                raise ValueError("Block 15 packed QSA causal receipt escaped its certified coordinate")
            qsa15_packed_causal_receipts[arm] = report
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_shared5_boundaries"] = {
                    rank: [site for site in SHARED5_INTERNAL_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    shared5_causal_receipts = {}
    if (root / "first-decode-panel-shared5-gate-up-causal").is_file():
        cell = read(root / "shared5-gate-up-causal-certificate.json")
        source = root / "shared5-gdn20-causal-baseline.json"
        baseline = read(source) if source.is_file() else read(shared5_gdn20_baseline)["focal_logit_sha256"]
        if (not frozen_solo_before_gdn17(focal_hashes["solo"], baseline["solo"])
                or any(value != baseline["grouped"][pos] for pos, value in focal_hashes["grouped"].items()
                       if int(pos) < 50)):
            raise ValueError("Shared and Block 20 interventions changed frozen focal controls")
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            report = read(root / f"{prefix}first-decode-panel-shared5-gate-up-causal-position-52-rank-1.json")
            observed = panel[arm][52]["1"]
            if (report != dict(position=52, rank=1, rows=rows, index=3, unchanged_rows=True,
                               coordinates=cell["stock_vs_reference_indices"][arm],
                               effective_sha256=cell["payload"]["reference_sha256"])
                    or observed["shared5.gate_up"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or observed["shared5.gate_up_effective"]["sha256"] != cell["payload"]["reference_sha256"]):
                raise ValueError("Shared gate-up replay missed its certified output")
            shared5_causal_receipts[arm] = report
    if shared5_gdn20_baseline.is_file() and not shared5_causal_receipts:
        expected = read(shared5_gdn20_baseline)
        if (not packed_followup_baseline.is_file() or focal_hashes != expected["focal_logit_sha256"]
                or window != {int(pos): cell for pos, cell in expected["score_window"].items()}):
            raise ValueError("Shared and Block 20 capture changed the verified packed follow-up")
    if shared5_gdn20_baseline.is_file():
        for pos in score_positions:
            if pos >= position:
                window[pos]["different_gdn20_boundaries"] = {
                    rank: [site for site in GDN20_FRONTIER_SITES
                           if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                    for rank in ("0", "1")
                }
    if gdn17_pos51_baseline.is_file():
        baseline = read(gdn17_pos51_baseline)
        if not shared5_causal_receipts or any(
            value != baseline[arm][pos] for arm, rows in focal_hashes.items()
            for pos, value in rows.items() if int(pos) < min(51, solo_change_position)
        ):
            raise ValueError("Block 17 replay changed a position before its certified causal scope")
    if successor_outputs.is_file():
        if not gdn17_out_baseline.is_file() and focal_hashes != read(successor_outputs):
            raise ValueError("Successor observer changed the guarded full-logit baseline")
        for pos in (50, 51, 52):
            window[pos]["different_successor_output_boundaries"] = {
                rank: [site for site in SUCCESSOR_OUTPUT_TRACE_SITES
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    gdn17_out_receipts = {}
    if gdn17_out_baseline.is_file():
        baseline = read(gdn17_out_baseline)
        if not successor_outputs.is_file() or any(
            value != baseline[arm][pos] for arm, rows in focal_hashes.items()
            for pos, value in rows.items() if int(pos) < min(51, solo_change_position)
        ):
            raise ValueError("Block 17 output replay changed an earlier focal row")
        for rank in (0, 1):
            marker = f"gdn17-out-pos51-rank{rank}"
            cell = read(root / f"{marker}-certificate.json")
            for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
                report = read(root / f"{prefix}first-decode-panel-{marker}-position-51-rank-{rank}.json")
                sites = panel[arm][51][str(rank)]
                if (report != dict(position=51, rank=rank, rows=rows, index=2, unchanged_rows=True,
                                   coordinates=cell["stock_vs_reference_indices"][arm],
                                   effective_sha256=cell["payload"]["reference_sha256"])
                        or sites["gdn17.out_local"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["gdn17.out_pos51_effective"]["sha256"] != cell["payload"]["reference_sha256"]):
                    raise ValueError("Block 17 output replay escaped its certified coordinates")
                gdn17_out_receipts[f"{arm}:{rank}"] = report
    qsa23_gdn6 = root / "first-decode-panel-qsa23-gdn6-operands.json"
    if qsa23_gdn6.is_file() and (
        len(gdn17_out_receipts) != 4
        or (not qsa23_gdn6_causal.is_file() and focal_hashes != read(qsa23_gdn6))
    ):
        raise ValueError("QSA23 and GDN6 operand capture changed the verified full logits")
    qsa23_receipts = {}
    if qsa23_gdn6_causal.is_file():
        baseline = read(qsa23_gdn6_causal)
        if not qsa23_gdn6.is_file() or not frozen_logits(focal_hashes, baseline):
            raise ValueError("QSA23 and GDN6 intervention changed earlier focal logits")
        for marker, rank, stock_site, effective_site in (
            ("qsa23-packed-causal", 1, "qsa23.raw-qkv", "qsa23.effective_qkv_causal"),
            ("qsa23-out-causal", 0, "qsa23.out_local", "qsa23.effective_out_causal"),
        ):
            cell = read(root / f"{marker}-certificate.json")
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-50-rank-{rank}.json")
                sites = panel[arm][50][str(rank)]
                reference = cell["payload"]["reference_sha256"]
                if (receipt != dict(position=50, rank=rank, rows=width, index=1, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm],
                                    effective_sha256=reference)
                        or sites[stock_site]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites[effective_site]["sha256"] != reference):
                    raise ValueError("Block 23 replay escaped its authenticated output")
                qsa23_receipts[f"{marker}:{arm}"] = receipt
    successor_state = root / "first-decode-panel-successor-state.json"
    successor_causal = root / "successor-projections-causal-baseline.json"
    gdn6_entry_state = {}
    if successor_state.is_file():
        if (not successor_causal.is_file() and focal_hashes != read(successor_state)) or len(qsa23_receipts) != 4:
            raise ValueError("Successor state probe changed the prior replay")
        for rank in (0, 1):
            arms = {}
            for arm, prefix in (("solo", "solo-"), ("grouped", "")):
                receipt = read(root / f"{prefix}first-decode-panel-gdn6-state-position-49-rank-{rank}.json")
                state = receipt["state"]
                geometry = state_entries[49]["states"][arm][rank]["2"]
                if ((receipt["position"], receipt["rank"], receipt["history_sha256"])
                        != (49, rank, mixed["history_sha256"])
                        or any(state[field] != geometry[field] for field in ("accepted", "history_window"))):
                    raise ValueError("Block 6 state probe changed its focal ownership or geometry")
                arms[arm] = state
            gdn6_entry_state[rank] = dict(arms=arms, comparisons={
                name: arms["solo"][name] == arms["grouped"][name] for name in ("convolution", "recurrent")
            })
        for pos in (50, 51, 52):
            window[pos]["different_successor_state_boundaries"] = {
                rank: [site for site in SUCCESSOR_STATE_TRACE_SITES
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    successor_operands = root / "first-decode-panel-successor-operands.json"
    if successor_operands.is_file() and (
        not gdn6_entry_state or (not successor_causal.is_file() and focal_hashes != read(successor_operands))
    ):
        raise ValueError("Successor operand capture changed the guarded full-logit baseline")
    successor_projection_receipts = {}
    if successor_causal.is_file():
        if not successor_operands.is_file() or not frozen_logits(focal_hashes, read(successor_causal)):
            raise ValueError("Successor projection replay changed the earlier frozen rows")
        for marker, pos, rank, stock_site, effective_site in (
            ("qsa19-packed-next-causal", 51, 1, "qsa19.raw-qkv", "qsa19.effective_qkv_causal"),
            ("qsa19-out-next-causal", 51, 0, "qsa19.out_local", "qsa19.effective_out_causal"),
            ("gdn25-packed-rank0-causal", 50, 0, "gdn25.qkvz_raw", "gdn25.effective_qkvz_causal"),
            ("gdn25-packed-rank1-causal", 50, 1, "gdn25.qkvz_raw", "gdn25.effective_qkvz_causal"),
        ):
            cell = read(root / f"{marker}-certificate.json")
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-{pos}-rank-{rank}.json")
                sites = panel[arm][pos][str(rank)]
                reference = cell["payload"]["reference_sha256"]
                if (receipt != dict(position=pos, rank=rank, rows=width, index=pos - 49, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites[stock_site]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites[effective_site]["sha256"] != reference):
                    raise ValueError("Successor projection escaped its authenticated row")
                successor_projection_receipts[f"{marker}:{arm}"] = receipt
    gdn6_recurrence = root / "first-decode-panel-gdn6-recurrence.json"
    later_causal = root / "later-projections-causal-baseline.json"
    if gdn6_recurrence.is_file() and (
        (not later_causal.is_file() and focal_hashes != read(gdn6_recurrence))
        or len(successor_projection_receipts) != 8
        or not all((root / f"{prefix}first-decode-panel-gdn6-recurrence-position-49-rank-{rank}.pt").is_file()
                   for prefix in ("solo-", "") for rank in (0, 1))
    ):
        raise ValueError("Recurrent capture changed the verified wire or omitted a native packet")
    later_projections = root / "first-decode-panel-qsa27-gdn21.json"
    if later_projections.is_file():
        if not gdn6_recurrence.is_file() or (not later_causal.is_file() and focal_hashes != read(later_projections)):
            raise ValueError("Block 21 and 27 projection capture changed the guarded logits")
        for pos in (50, 51):
            window[pos]["different_later_projection_boundaries"] = {
                rank: [site for site in QSA27_GDN21_TRACE_SITES
                       if panel["solo"][pos][rank][site] != panel["grouped"][pos][rank][site]]
                for rank in ("0", "1")
            }
    later_receipts = {}
    if later_causal.is_file():
        if not later_projections.is_file() or not frozen_logits(focal_hashes, read(later_causal)):
            raise ValueError("Later projections changed the earlier frozen rows")
        for marker, pos, rank, stock_site, effective_site in (
            ("qsa27-packed-next-causal", 50, 1, "qsa27.raw-qkv", "qsa27.effective_qkv_causal"),
            ("qsa27-out-next-causal", 50, 0, "qsa27.out_local", "qsa27.effective_out_causal"),
            ("gdn21-packed-next-causal", 51, 0, "gdn21.qkvz_raw", "gdn21.effective_qkvz_causal"),
        ):
            cell = read(root / f"{marker}-certificate.json")
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-{pos}-rank-{rank}.json")
                sites = panel[arm][pos][str(rank)]
                reference = cell["payload"]["reference_sha256"]
                if (receipt != dict(position=pos, rank=rank, rows=width, index=pos - 49, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites[stock_site]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites[effective_site]["sha256"] != reference):
                    raise ValueError("Later projection escaped its authenticated row")
                later_receipts[f"{marker}:{arm}"] = receipt
    gdn21_gdn28 = root / "first-decode-panel-gdn21-gdn28.json"
    gdn28_causal = root / "gdn28-out-causal-baseline.json"
    gdn21_entry_state = {}
    if gdn21_gdn28.is_file():
        if (not gdn28_causal.is_file() and focal_hashes != read(gdn21_gdn28)) or len(later_receipts) != 6:
            raise ValueError("Block 21 and 28 probe changed the preceding guarded replay")
        for rank in (0, 1):
            arms = {}
            for arm, prefix in (("solo", "solo-"), ("grouped", "")):
                receipt = read(root / f"{prefix}first-decode-panel-gdn21-state-position-49-rank-{rank}.json")
                state = receipt["state"]
                geometry = state_entries[49]["states"][arm][rank]["2"]
                if ((receipt["position"], receipt["rank"], receipt["history_sha256"])
                        != (49, rank, mixed["history_sha256"])
                        or any(state[field] != geometry[field] for field in ("accepted", "history_window"))):
                    raise ValueError("Block 21 state lost its authenticated owner")
                arms[arm] = state
            gdn21_entry_state[rank] = dict(arms=arms, comparisons={
                name: arms["solo"][name] == arms["grouped"][name] for name in ("convolution", "recurrent")
            })
        window[50]["different_gdn28_boundaries"] = {
            rank: [site for site in GDN28_TRACE_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    gdn28_receipts = {}
    if gdn28_causal.is_file():
        if not gdn21_gdn28.is_file() or not frozen_logits(focal_hashes, read(gdn28_causal)):
            raise ValueError("Block 28 output replay changed the earlier frozen rows")
        cell = read(root / "gdn28-out-causal-certificate.json")
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-gdn28-out-causal-position-50-rank-1.json")
            sites = panel[arm][50]["1"]
            reference = cell["payload"]["reference_sha256"]
            if (receipt != dict(position=50, rank=1, rows=width, index=1, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                    or sites["gdn28.out_local"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or sites["gdn28.effective_out_causal"]["sha256"] != reference):
                raise ValueError("Block 28 output replay escaped its authenticated coordinate")
            gdn28_receipts[arm] = receipt
    gdn21_recurrence = root / "first-decode-panel-gdn21-recurrence.json"
    shared28_causal = root / "shared28-gate-up-causal-baseline.json"
    if gdn21_recurrence.is_file() and (
        (not shared28_causal.is_file() and focal_hashes != read(gdn21_recurrence)) or len(gdn28_receipts) != 2
        or not all((root / f"{prefix}first-decode-panel-gdn21-recurrence-position-49-rank-{rank}.pt").is_file()
                   for prefix in ("solo-", "") for rank in (0, 1))
    ):
        raise ValueError("Block 21 recurrent capture changed the wire or omitted a native packet")
    if gdn21_recurrence.is_file():
        window[50]["different_moe28_boundaries"] = {
            rank: [site for site in MOE28_TRACE_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    moe28_operators = root / "first-decode-panel-moe28-operators.json"
    if moe28_operators.is_file():
        if not gdn21_recurrence.is_file() or (not shared28_causal.is_file() and focal_hashes != read(moe28_operators)):
            raise ValueError("Block 28 MoE operator capture changed the graded logits")
        window[50]["different_moe28_operator_boundaries"] = {
            rank: [site for site in MOE28_OPERATOR_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    shared28_receipts = {}
    if shared28_causal.is_file():
        if not moe28_operators.is_file() or not frozen_logits(focal_hashes, read(shared28_causal)):
            raise ValueError("Block 28 gate-up replay changed the earlier frozen rows")
        cell = read(root / "shared28-gate-up-causal-certificate.json")
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-shared28-gate-up-causal-position-50-rank-1.json")
            sites = panel[arm][50]["1"]
            reference = cell["payload"]["reference_sha256"]
            if (receipt != dict(position=50, rank=1, rows=width, index=1, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                    or sites["mlp28.shared_gate_up"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or sites["mlp28.shared_gate_up_effective"]["sha256"] != reference):
                raise ValueError("Block 28 gate-up replay escaped its authenticated coordinate")
            shared28_receipts[arm] = receipt
    gdn30_operators = root / "first-decode-panel-gdn30-operators.json"
    gdn30_causal = root / "gdn30-causal-baseline.json"
    if gdn30_operators.is_file():
        if len(shared28_receipts) != 2 or (not gdn30_causal.is_file() and focal_hashes != read(gdn30_operators)):
            raise ValueError("Block 30 operator capture changed the verified wire")
        window[50]["different_gdn30_boundaries"] = {
            rank: [site for site in GDN30_TRACE_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    gdn30_receipts = {}
    if gdn30_causal.is_file():
        if not gdn30_operators.is_file() or not frozen_logits(focal_hashes, read(gdn30_causal)):
            raise ValueError("Block 30 replay changed earlier frozen rows")
        sites_to_check = (
            ("gdn30-packed-causal", 0, "gdn30.qkvz_raw", "gdn30.effective_qkvz_causal"),
            ("gdn30-out-causal", 1, "gdn30.out_local", "gdn30.effective_out_causal"),
        )
        rank0_baseline = root / "gdn30-rank0-baseline.json"
        if rank0_baseline.is_file():
            if not frozen_logits(focal_hashes, read(rank0_baseline)):
                raise ValueError("Block 30 rank-zero correction changed the earlier frozen rows")
            sites_to_check += (("gdn30-out-rank0-causal", 0, "gdn30.out_local", "gdn30.effective_out_causal"),)
        for marker, rank, stock_site, effective_site in sites_to_check:
            cell = read(root / f"{marker}-certificate.json")
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-50-rank-{rank}.json")
                sites = panel[arm][50][str(rank)]
                reference = cell["payload"]["reference_sha256"]
                if (receipt != dict(position=50, rank=rank, rows=width, index=1, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites[stock_site]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites[effective_site]["sha256"] != reference):
                    raise ValueError("Block 30 replay escaped its authenticated row")
                gdn30_receipts[f"{marker}:{arm}"] = receipt
    moe30_operators = root / "first-decode-panel-moe30-operators.json"
    shared30_causal = root / "shared30-gate-up-causal-baseline.json"
    shared30_receipts = {}
    if shared30_causal.is_file():
        if not moe30_operators.is_file() or not frozen_logits(focal_hashes, read(shared30_causal)):
            raise ValueError("Block 30 gate-up replay changed the earlier frozen rows")
        cell = read(root / "shared30-gate-up-causal-certificate.json")
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-shared30-gate-up-causal-position-50-rank-0.json")
            sites = panel[arm][50]["0"]
            reference = cell["payload"]["reference_sha256"]
            if (receipt != dict(position=50, rank=0, rows=width, index=1, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                    or sites["mlp30.shared_gate_up"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or sites["mlp30.shared_gate_up_effective"]["sha256"] != reference):
                raise ValueError("Block 30 gate-up replay escaped its authenticated coordinate")
            shared30_receipts[arm] = receipt
    if moe30_operators.is_file():
        if len(gdn30_receipts) != 6 or (not shared30_causal.is_file() and focal_hashes != read(moe30_operators)):
            raise ValueError("Block 30 MoE probe changed the verified projection replay")
        window[50]["different_moe30_operator_boundaries"] = {
            rank: [site for site in grouped_moe_sites(30)
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    qsa31_grouped = root / "first-decode-panel-qsa31-operators.json"
    qsa31_causal = root / "qsa31-packed-causal-baseline.json"
    qsa31_grouped_receipts = {}
    if qsa31_causal.is_file():
        if not qsa31_grouped.is_file() or not frozen_logits(focal_hashes, read(qsa31_causal)):
            raise ValueError("Block 31 packed replay changed earlier frozen rows")
        for rank in (0, 1):
            marker = f"qsa31-packed-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-50-rank-{rank}.json")
                sites = panel[arm][50][str(rank)]
                if (receipt != dict(position=50, rank=rank, rows=width, index=1, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["qsa31.raw-qkv"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["qsa31.effective_qkv_causal"]["sha256"] != reference):
                    raise ValueError("Block 31 packed replay escaped its authenticated row")
                qsa31_grouped_receipts[f"{rank}:{arm}"] = receipt
    if qsa31_grouped.is_file():
        if len(shared30_receipts) != 2 or (not qsa31_causal.is_file() and focal_hashes != read(qsa31_grouped)):
            raise ValueError("Block 31 QSA capture changed the verified Block 30 replay")
        window[50]["different_qsa31_operator_boundaries"] = {
            rank: [site for site in grouped_qsa_sites(31)
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    hc35_causal = root / "hc35-packed-causal-baseline.json"
    qsa35_grouped = root / "first-decode-panel-qsa35-operators.json"
    if qsa35_grouped.is_file():
        if len(qsa31_grouped_receipts) != 4 or (not hc35_causal.is_file() and focal_hashes != read(qsa35_grouped)):
            raise ValueError("Block 35 QSA capture changed the verified Block 31 replay")
        window[50]["different_qsa35_operator_boundaries"] = {
            rank: [site for site in grouped_qsa_sites(35)
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    moe35_operators = root / "first-decode-panel-moe35-operators.json"
    if moe35_operators.is_file():
        if not qsa35_grouped.is_file() or (not hc35_causal.is_file() and focal_hashes != read(moe35_operators)):
            raise ValueError("Block 35 MoE capture changed the verified QSA comparison")
        window[50]["different_moe35_operator_boundaries"] = {
            rank: [site for site in grouped_moe_sites(35)
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    hc35_grouped = root / "first-decode-panel-hc35-operators.json"
    if hc35_grouped.is_file():
        if not moe35_operators.is_file() or (not hc35_causal.is_file() and focal_hashes != read(hc35_grouped)):
            raise ValueError("Block 35 HyperConnection observer changed the verified MoE comparison")
        window[50]["different_hc35_operator_boundaries"] = {
            rank: [site for site in HC35_GROUPED_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    hc35_packed = root / "first-decode-panel-hc35-packed.json"
    if hc35_packed.is_file() and (not hc35_grouped.is_file() or (not hc35_causal.is_file() and focal_hashes != read(hc35_packed))):
        raise ValueError("Block 35 packed operand capture changed the verified HC comparison")
    hc35_receipts = {}
    if hc35_causal.is_file():
        if not hc35_packed.is_file() or not frozen_logits(focal_hashes, read(hc35_causal)):
            raise ValueError("Block 35 packed replay changed earlier frozen rows")
        for rank in (0, 1):
            marker = f"hc35-packed-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-50-rank-{rank}.json")
                sites = panel[arm][50][str(rank)]
                if (receipt != dict(position=50, rank=rank, rows=width, index=1, unchanged_rows=True,
                                    coordinates=[] if arm == "solo" else [104], effective_sha256=reference)
                        or sites["layer35.mlp_hc_down_packed"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["layer35.mlp_hc_down_effective"]["sha256"] != reference):
                    raise ValueError("Block 35 packed replay escaped the authenticated low-rank word")
                hc35_receipts[f"{rank}:{arm}"] = receipt
    head50_causal = root / "successor-head-canonical.json"
    gdn21_successor = root / "gdn21-successor-recurrent-causal.json"
    gdn25_z = root / "gdn25-successor-z-baseline.json"
    gdn38_causal = root / "gdn38-output-causal-baseline.json"
    block39_grouped = root / "first-decode-panel-block39-operators.json"
    if block39_grouped.is_file():
        if len(hc35_receipts) != 4 or (not (gdn38_causal.is_file() or head50_causal.is_file()) and focal_hashes != read(block39_grouped)):
            raise ValueError("Block 39 observation changed the verified Block 35 replay")
        window[50]["different_block39_operator_boundaries"] = {
            rank: [site for site in grouped_block39_sites()
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    hc39_attention = root / "first-decode-panel-attn-hc39-operators.json"
    if hc39_attention.is_file():
        if not block39_grouped.is_file() or (not (gdn38_causal.is_file() or head50_causal.is_file()) and focal_hashes != read(hc39_attention)):
            raise ValueError("Block 39 attention HyperConnection observer changed the verified tail trace")
        window[50]["different_attn_hc39_operator_boundaries"] = {
            rank: [site for site in ATTN_HC39_GROUPED_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    tail_residual = root / "first-decode-panel-tail-residual.json"
    if tail_residual.is_file():
        if not hc39_attention.is_file() or (not (gdn38_causal.is_file() or head50_causal.is_file()) and focal_hashes != read(tail_residual)):
            raise ValueError("Tail residual capture changed the verified Block 39 trace")
        window[50]["different_tail_residual_boundaries"] = {
            rank: [site for site in TAIL_RESIDUAL_GROUPED_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    block38_residual = root / "first-decode-panel-block38-residual.json"
    if block38_residual.is_file():
        if not tail_residual.is_file() or (not (gdn38_causal.is_file() or head50_causal.is_file()) and focal_hashes != read(block38_residual)):
            raise ValueError("Block 38 observer changed the verified tail residual comparison")
        window[50]["different_block38_residual_boundaries"] = {
            rank: [site for site in BLOCK38_RESIDUAL_SITES
                   if panel["solo"][50][rank][site] != panel["grouped"][50][rank][site]]
            for rank in ("0", "1")
        }
    gdn38_receipts = {}
    if gdn38_causal.is_file():
        if not block38_residual.is_file() or not frozen_logits(focal_hashes, read(gdn38_causal)):
            raise ValueError("Block 38 output replay changed earlier frozen rows")
        for rank in (0, 1):
            marker = f"gdn38-out-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-50-rank-{rank}.json")
                sites = panel[arm][50][str(rank)]
                if (receipt != dict(position=50, rank=rank, rows=width, index=1, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["gdn38.out_local"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["gdn38.out_effective"]["sha256"] != reference):
                    raise ValueError("Block 38 output replay escaped the authenticated coordinate")
                gdn38_receipts[f"{rank}:{arm}"] = receipt
    head50_receipts = {}
    if head50_causal.is_file():
        plan = read(head50_causal)
        baseline = read(root / "successor-head-baseline.json")
        expected = {arm: dict(rows, **{"50": plan["assembled_reference_sha256"]})
                    for arm, rows in baseline.items()}
        if (len(gdn38_receipts) != 4 or not window[50]["full_logits_exact"]
                or (not gdn21_successor.is_file() and focal_hashes != expected)):
            raise ValueError("Vocabulary replay failed exact full-vocabulary or frozen-window checks")
        for rank in (0, 1):
            cell = plan["ranks"][str(rank)]
            for arm, native_arm, rows in (("solo", "solo", 4), ("grouped", "mixed", 8)):
                result = read(root / f"successor-head-canonical-{native_arm}-rank-{rank}.json")
                stock = cell[native_arm]
                if (result != dict(position=50, rank=rank, rows=rows, index=1,
                                   changed=stock["differences_vs_reference"], peer_rows_exact=True,
                                   effective_sha256=cell["reference_sha256"])
                        or panel[arm][50][str(rank)]["head.local"]["sha256"] != stock["stock_sha256"]):
                    raise ValueError("Vocabulary replay escaped the frozen rank and row")
                head50_receipts[f"{rank}:{arm}"] = result
    gdn21_successor_receipts = {}
    if gdn21_successor.is_file():
        plan = read(gdn21_successor)
        baseline = read(root / "gdn21-successor-baseline.json")
        if (len(head50_receipts) != 4 or (not gdn25_z.is_file() and focal_hashes["solo"] != baseline["solo"])
                or any(focal_hashes["grouped"][pos] != baseline["grouped"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 21 successor replay changed the solo or earlier grouped raw scores")
        for arm, rows in (("solo", 4), ("grouped", 8)):
            receipt = read(root / f"gdn21-successor-recurrent-{arm}.json")
            if (receipt != dict(position=51, index=2, rank=1, rows=rows,
                                coordinates=[] if arm == "solo" else plan["coordinate"],
                                output_sha256=plan["reference_sha256"],
                                state_writes_sha256=plan["packet_sha256"][arm]["written"])
                    or panel[arm][51]["1"]["gdn21.recurrent"]["sha256"] != plan["reference_sha256"]):
                raise ValueError("Block 21 successor recurrence failed state-preserving live replay")
            gdn21_successor_receipts[arm] = receipt
    block21_successor = root / "first-decode-panel-block21-successor-operators.json"
    shared21_causal = root / "shared21-gate-up-causal-baseline.json"
    if block21_successor.is_file():
        if len(gdn21_successor_receipts) != 2 or (not shared21_causal.is_file() and focal_hashes != read(block21_successor)):
            raise ValueError("Block 21 successor observer changed the verified recurrence replay")
        window[51]["different_block21_successor_boundaries"] = {
            rank: [site for site in block21_successor_sites()
                   if panel["solo"][51][rank][site] != panel["grouped"][51][rank][site]]
            for rank in ("0", "1")
        }
    shared21_receipts = {}
    if shared21_causal.is_file():
        baseline = read(shared21_causal)
        if (not block21_successor.is_file() or (not gdn25_z.is_file() and focal_hashes["solo"] != baseline["solo"])
                or any(focal_hashes["grouped"][pos] != baseline["grouped"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 21 shared gate-up replay changed frozen earlier scores")
        cell = read(root / "shared21-gate-up-causal-certificate.json")
        reference = cell["payload"]["reference_sha256"]
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-shared21-gate-up-causal-position-51-rank-1.json")
            sites = panel[arm][51]["1"]
            if (receipt != dict(position=51, rank=1, rows=width, index=2, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                    or sites["mlp21.shared_gate_up"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or sites["mlp21.shared_gate_up_effective"]["sha256"] != reference):
                raise ValueError("Block 21 shared replay escaped its certified coordinate")
            shared21_receipts[arm] = receipt
    gdn28_successor = root / "gdn28-successor-packed-baseline.json"
    gdn25_z_receipts = {}
    if gdn25_z.is_file():
        baseline = read(gdn25_z)
        if (len(shared21_receipts) != 2
                or (not gdn28_successor.is_file() and focal_hashes["grouped"] != baseline["grouped"])
                or any(focal_hashes["solo"][pos] != baseline["solo"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 25 gate replay changed grouped or earlier solo scores")
        cell = read(root / "gdn25-successor-z-causal-certificate.json")
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-gdn25-successor-z-causal-position-51-rank-1.json")
            sites = panel[arm][51]["1"]
            payload = cell["arm_payloads"][arm]
            if (receipt != dict(position=51, rank=1, rows=width, index=2, unchanged_rows=True,
                                coordinates=[5805] if arm == "solo" else [], effective_sha256=payload["reference_sha256"])
                    or sites["gdn25.qkvz_raw"]["sha256"] != payload["stock_sha256"][arm]
                    or sites["gdn25.successor_z_effective"]["sha256"] != payload["reference_sha256"]):
                raise ValueError("Block 25 gate replay escaped its certified coordinate")
            gdn25_z_receipts[arm] = receipt
    gdn28_successor_receipts = {}
    gdn36_successor = root / "gdn36-successor-output-baseline.json"
    if gdn28_successor.is_file():
        baseline = read(gdn28_successor)
        if (len(gdn25_z_receipts) != 2 or (not gdn36_successor.is_file() and focal_hashes["solo"] != baseline["solo"])
                or any(focal_hashes["grouped"][pos] != baseline["grouped"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 28 successor replay changed frozen earlier or solo scores")
        cell = read(root / "gdn28-successor-packed-causal-certificate.json")
        reference = cell["payload"]["reference_sha256"]
        for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
            receipt = read(root / f"{prefix}first-decode-panel-gdn28-successor-packed-causal-position-51-rank-1.json")
            sites = panel[arm][51]["1"]
            if (receipt != dict(position=51, rank=1, rows=width, index=2, unchanged_rows=True,
                                coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                    or sites["gdn28.qkvz_raw"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                    or sites["gdn28.successor_packed_effective"]["sha256"] != reference):
                raise ValueError("Block 28 successor replay escaped the certified coordinate")
            gdn28_successor_receipts[arm] = receipt
    qsa31_successor = root / "first-decode-panel-qsa31-successor.json"
    qsa31_successor_causal = root / "qsa31-successor-causal-baseline.json"
    if qsa31_successor.is_file():
        if len(gdn28_successor_receipts) != 2 or (not qsa31_successor_causal.is_file() and focal_hashes != read(qsa31_successor)):
            raise ValueError("Block 31 successor capture changed the verified score window")
        window[51]["different_qsa31_successor_boundaries"] = {
            rank: [site for site in grouped_qsa_sites(31)
                   if panel["solo"][51][rank][site] != panel["grouped"][51][rank][site]]
            for rank in ("0", "1")
        }
    qsa31_successor_receipts = {}
    if qsa31_successor_causal.is_file():
        baseline = read(qsa31_successor_causal)
        if (not qsa31_successor.is_file() or (not gdn36_successor.is_file() and focal_hashes["solo"] != baseline["solo"])
                or any(focal_hashes["grouped"][pos] != baseline["grouped"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 31 successor replay changed frozen earlier or solo scores")
        for rank in (0, 1):
            marker = f"qsa31-successor-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-51-rank-{rank}.json")
                sites = panel[arm][51][str(rank)]
                if (receipt != dict(position=51, rank=rank, rows=width, index=2, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["qsa31.raw-qkv"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["qsa31.successor_packed_effective"]["sha256"] != reference):
                    raise ValueError("Block 31 successor packed replay escaped its authenticated row")
                qsa31_successor_receipts[f"{rank}:{arm}"] = receipt
    block36_successor = root / "first-decode-panel-block36-successor.json"
    if block36_successor.is_file():
        if len(qsa31_successor_receipts) != 4 or (not gdn36_successor.is_file() and focal_hashes != read(block36_successor)):
            raise ValueError("Block 36 capture changed the verified Block 31 replay")
        window[51]["different_block36_successor_boundaries"] = {
            rank: [site for site in BLOCK36_SUCCESSOR_SITES
                   if panel["solo"][51][rank][site] != panel["grouped"][51][rank][site]]
            for rank in ("0", "1")
        }
    gdn36_successor_receipts = {}
    if gdn36_successor.is_file():
        baseline = read(gdn36_successor)
        if (not block36_successor.is_file()
                or any(focal_hashes[arm][pos] != baseline[arm][pos]
                       for arm in ("solo", "grouped") for pos in ("48", "49", "50"))):
            raise ValueError("Block 36 successor output replay changed frozen earlier scores")
        for rank in (0, 1):
            marker = f"gdn36-successor-out-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-51-rank-{rank}.json")
                sites = panel[arm][51][str(rank)]
                if (receipt != dict(position=51, rank=rank, rows=width, index=2, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["gdn36.out_local"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["gdn36.successor_out_effective"]["sha256"] != reference):
                    raise ValueError("Block 36 successor output replay escaped its authenticated row")
                gdn36_successor_receipts[f"{rank}:{arm}"] = receipt
    moe36_operators = root / "first-decode-panel-moe36-operators.json"
    shared36_causal = root / "shared36-gate-up-causal-baseline.json"
    if moe36_operators.is_file():
        if len(gdn36_successor_receipts) != 4 or (not shared36_causal.is_file() and focal_hashes != read(moe36_operators)):
            raise ValueError("Block 36 MoE capture changed the verified GDN output replay")
        window[51]["different_moe36_operator_boundaries"] = {
            rank: [site for site in grouped_moe_sites(36)
                   if panel["solo"][51][rank][site] != panel["grouped"][51][rank][site]]
            for rank in ("0", "1")
        }
    shared36_receipts = {}
    if shared36_causal.is_file():
        baseline = read(shared36_causal)
        if (not moe36_operators.is_file() or any(
                focal_hashes[arm][pos] != baseline[arm][pos]
                for arm in ("solo", "grouped") for pos in ("48", "49", "50"))):
            raise ValueError("Block 36 shared replay changed frozen earlier scores")
        for rank in (0, 1):
            marker = f"shared36-r{rank}-gate-up-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-51-rank-{rank}.json")
                sites = panel[arm][51][str(rank)]
                if (receipt != dict(position=51, rank=rank, rows=width, index=2, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["mlp36.shared_gate_up"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["mlp36.shared_gate_up_effective"]["sha256"] != reference):
                    raise ValueError("Block 36 shared replay escaped its certified coordinate")
                shared36_receipts[f"{rank}:{arm}"] = receipt
    qsa39_successor = root / "first-decode-panel-qsa39-successor.json"
    qsa39_successor_causal = root / "qsa39-successor-causal-baseline.json"
    if qsa39_successor.is_file():
        if len(shared36_receipts) != 4 or (not qsa39_successor_causal.is_file() and focal_hashes != read(qsa39_successor)):
            raise ValueError("Block 39 successor capture changed the verified Block 36 replay")
        window[51]["different_qsa39_successor_boundaries"] = {
            rank: [site for site in grouped_qsa_sites(39)
                   if panel["solo"][51][rank][site] != panel["grouped"][51][rank][site]]
            for rank in ("0", "1")
        }
    qsa39_successor_receipts = {}
    if qsa39_successor_causal.is_file():
        baseline = read(qsa39_successor_causal)
        if (not qsa39_successor.is_file() or (not gdn36_successor.is_file() and focal_hashes["solo"] != baseline["solo"])
                or any(focal_hashes["grouped"][pos] != baseline["grouped"][pos] for pos in ("48", "49", "50"))):
            raise ValueError("Block 39 successor replay changed frozen earlier scores")
        for rank in (0, 1):
            marker = f"qsa39-successor-r{rank}-causal"
            cell = read(root / f"{marker}-certificate.json")
            reference = cell["payload"]["reference_sha256"]
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt = read(root / f"{prefix}first-decode-panel-{marker}-position-51-rank-{rank}.json")
                sites = panel[arm][51][str(rank)]
                if (receipt != dict(position=51, rank=rank, rows=width, index=2, unchanged_rows=True,
                                    coordinates=cell["stock_vs_reference_indices"][arm], effective_sha256=reference)
                        or sites["qsa39.raw-qkv"]["sha256"] != cell["payload"]["stock_sha256"][arm]
                        or sites["qsa39.successor_packed_effective"]["sha256"] != reference):
                    raise ValueError("Block 39 successor packed replay escaped its authenticated row")
                qsa39_successor_receipts[f"{rank}:{arm}"] = receipt
    head51_causal = root / "head51-canonical.json"
    head51_receipts = {}
    if head51_causal.is_file():
        plan = read(head51_causal)
        baseline = read(root / "head51-baseline.json")
        expected = {arm: dict(rows, **{"51": plan["assembled_reference_sha256"]})
                    for arm, rows in baseline.items()}
        if (len(qsa39_successor_receipts) != 4 or not window[51]["full_logits_exact"]
                or focal_hashes != expected):
            raise ValueError("Vocabulary replay failed exact full-vocabulary or frozen-window checks")
        for rank in (0, 1):
            cell = plan["ranks"][str(rank)]
            for arm, native_arm, rows in (("solo", "solo", 4), ("grouped", "mixed", 8)):
                result = read(root / f"head51-canonical-{native_arm}-rank-{rank}.json")
                stock = cell[native_arm]
                if (result != dict(position=51, rank=rank, rows=rows, index=2,
                                   changed=stock["differences_vs_reference"], peer_rows_exact=True,
                                   effective_sha256=cell["reference_sha256"])
                        or panel[arm][51][str(rank)]["head.local"]["sha256"] != stock["stock_sha256"]):
                    raise ValueError("Vocabulary replay escaped the frozen rank and row")
                head51_receipts[f"{rank}:{arm}"] = result
    return dict(run=run.name, position=position, restored_stream=stream, receipts=receipts,
                ple_causal_receipts=ple_causal_receipts,
                qsa7_causal_receipts=qsa7_causal_receipts, packed_causal_receipts=packed_causal_receipts,
                gdn2_producer_receipts=gdn2_producer_receipts, frontier_output_receipts=frontier_output_receipts,
                qsa15_packed_causal_receipts=qsa15_packed_causal_receipts,
                shared5_causal_receipts=shared5_causal_receipts,
                gdn17_out_receipts=gdn17_out_receipts,
                qsa23_gdn6_frozen=qsa23_gdn6.is_file() and not qsa23_gdn6_causal.is_file(),
                qsa23_receipts=qsa23_receipts, gdn6_entry_state=gdn6_entry_state,
                successor_operands_frozen=successor_operands.is_file() and not successor_causal.is_file(),
                successor_projection_receipts=successor_projection_receipts,
                gdn6_recurrence_frozen=gdn6_recurrence.is_file(),
                later_projections_frozen=later_projections.is_file() and not later_causal.is_file(),
                later_projection_receipts=later_receipts, gdn21_entry_state=gdn21_entry_state,
                gdn28_receipts=gdn28_receipts, gdn21_recurrence_frozen=gdn21_recurrence.is_file(),
                moe28_operators_frozen=moe28_operators.is_file() and not shared28_causal.is_file(),
                shared28_receipts=shared28_receipts, gdn30_operators_frozen=gdn30_operators.is_file() and not gdn30_causal.is_file(),
                gdn30_receipts=gdn30_receipts, moe30_operators_frozen=moe30_operators.is_file() and not shared30_causal.is_file(),
                shared30_receipts=shared30_receipts, qsa31_grouped_receipts=qsa31_grouped_receipts,
                moe35_operators_frozen=moe35_operators.is_file(), hc35_packed_frozen=hc35_packed.is_file() and not hc35_causal.is_file(),
                hc35_receipts=hc35_receipts, attn_hc39_frozen=hc39_attention.is_file(),
                block38_residual_frozen=block38_residual.is_file() and not gdn38_causal.is_file(),
                gdn38_receipts=gdn38_receipts, head50_receipts=head50_receipts, gdn21_successor_receipts=gdn21_successor_receipts,
                block21_successor_frozen=block21_successor.is_file() and not shared21_causal.is_file(),
                shared21_receipts=shared21_receipts, gdn25_z_receipts=gdn25_z_receipts, gdn28_successor_receipts=gdn28_successor_receipts,
                qsa31_successor_frozen=qsa31_successor.is_file() and not qsa31_successor_causal.is_file(),
                qsa31_successor_receipts=qsa31_successor_receipts, block36_successor_frozen=block36_successor.is_file() and not gdn36_successor.is_file(),
                gdn36_successor_receipts=gdn36_successor_receipts, moe36_operators_frozen=moe36_operators.is_file() and not shared36_causal.is_file(),
                shared36_receipts=shared36_receipts, qsa39_successor_frozen=qsa39_successor.is_file() and not qsa39_successor_causal.is_file(),
                qsa39_successor_receipts=qsa39_successor_receipts, head51_receipts=head51_receipts,
                ple_operand_fingerprints=ple_operand_fingerprints,
                hc0_causal_receipts=hc0_causal_receipts,
                hc0_operand_fingerprints=operand_fingerprints,
                gdn_state_entries=state_entries, gdn14_entry_state=gdn14_entry_state,
                score_window=window,
                head_receipts=head_receipts if applying_head else None,
                qsa31_receipts=qsa31_receipts if applying_qsa31 else None,
                block31_boundaries={
                    placement: {rank: {site: cells[site] for site in block31_sites}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if capture31 else None,
                tail_carry_boundaries={
                    placement: {rank: {site: cells[site] for site in TAIL_CARRY_DECODE_SITES}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if tail_carry else None,
                gdn24_receipts=gdn24_receipts if applying_gdn24 else None,
                block23_24_boundaries={
                    placement: {rank: {site: cells[site] for site in block23_24_sites}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block23_24 else None,
                gdn22_out_receipts=gdn22_out_receipts if applying_gdn22_out else None,
                gdn22_receipts=gdn22_receipts if applying_gdn22 else None,
                gdn21_receipts=gdn21_receipts if applying_gdn21 else None,
                carry20_21_boundaries={
                    placement: {rank: {site: cells[site] for site in carry_sites}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if carry20_21 else None,
                block22_boundaries={
                    placement: {rank: {site: cells[site] for site in block22_sites}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block22 else None,
                qsa19_receipts=qsa19_receipts if applying_qsa19 else None,
                stock_bracket_exact=True, peer_full_logit_rows_exact=16,
                gdn4_receipts=gdn4_receipts if applying_gdn4 else None,
                hc10_receipts=hc_receipts if applying_hc10 else None,
                qsa15_receipts=qsa15_receipts if applying_qsa15 else None,
                gdn16_receipts=gdn16_receipts if applying_gdn16 else None,
                first_remaining={rank: next((site for site in values if site != "qsa.raw-qkv"
                                             and (not applying_gdn4 or site != "gdn4.qkvz_raw")
                                             and (not applying_hc10 or site != "layer10.hc_mix.down_packed")
                                             and (not applying_qsa15 or site != "qsa15.out_local")), None)
                                 for rank, values in unequal.items()},
                remaining_boundaries=unequal,
                focal_logit_differences=differences, focal_logit_sha256=focal_hashes,
                block4_boundaries={
                    placement: {rank: {site: cells[site] for site in BLOCK4_DECODE_SITES}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block4 else None,
                block10_boundaries={
                    placement: {rank: {site: cells[site] for site in BLOCK10_DECODE_SITES}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block10 else None,
                carry_boundaries={
                    placement: {rank: {site: cells[site] for site in (*CARRY_DECODE_SITES, *BLOCK10_HC_SITES)}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if carry else None,
                hc10_routes=hc_routes if hc10 else None,
                hc10_boundaries={
                    placement: {rank: {site: cells[site] for site in (*HC10_DECODE_SITES, "layer10.hc_mix.down_effective") if site in cells}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if hc10 else None,
                block15_boundaries={
                    placement: {rank: {site: cells[site] for site in (*LATE_CARRY_DECODE_SITES, *BLOCK15_DECODE_SITES, *QSA15_OUT_DECODE_SITES,
                                                                    "qsa15.out_effective") if site in cells}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block15 else None,
                block17_boundaries={
                    placement: {rank: {site: cells[site] for site in (*BLOCK17_DECODE_SITES, *BLOCK17_CARRY_SITES)}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block17 else None,
                block16_boundaries={
                    placement: {rank: {site: cells[site] for site in (*BLOCK16_DECODE_SITES, "gdn16.out_canonical") if site in cells}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block16 else None,
                block19_boundaries={
                    placement: {rank: {site: cells[site] for site in BLOCK19_DECODE_SITES}
                                for rank, cells in ranks.items()}
                    for placement, ranks in traces.items()
                } if block19 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "mixed", "decoder", "block3", "certificate"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--gdn4", type=Path)
    parser.add_argument("--frontier", type=Path)
    parser.add_argument("--carry-frontier", type=Path)
    parser.add_argument("--hc-frontier", type=Path)
    parser.add_argument("--hc-causal-frontier", type=Path)
    parser.add_argument("--hc-certificate", type=Path)
    parser.add_argument("--block15-frontier", type=Path)
    parser.add_argument("--qsa15-out-frontier", type=Path)
    parser.add_argument("--qsa15-out-certificate", type=Path)
    parser.add_argument("--block17-frontier", type=Path)
    parser.add_argument("--block16-frontier", type=Path)
    parser.add_argument("--gdn16-frontier", type=Path)
    parser.add_argument("--gdn16-certificate", type=Path)
    parser.add_argument("--block19-frontier", type=Path)
    parser.add_argument("--qsa19-certificate", type=Path)
    parser.add_argument("--qsa19-baseline", type=Path)
    parser.add_argument("--block22-frontier", type=Path)
    parser.add_argument("--carry20-21-frontier", type=Path)
    parser.add_argument("--capture-frontier", type=Path)
    parser.add_argument("--gdn21-certificate", type=Path)
    parser.add_argument("--gdn21-baseline", type=Path)
    parser.add_argument("--gdn22-frontier", type=Path)
    parser.add_argument("--gdn22-certificate", type=Path)
    parser.add_argument("--gdn22-baseline", type=Path)
    parser.add_argument("--gdn22-out-certificate", type=Path)
    parser.add_argument("--gdn22-out-baseline", type=Path)
    parser.add_argument("--block23-24-frontier", type=Path)
    parser.add_argument("--gdn24-frontier", type=Path)
    parser.add_argument("--gdn24-certificate", type=Path)
    parser.add_argument("--gdn24-baseline", type=Path)
    parser.add_argument("--tail-carry-frontier", type=Path)
    parser.add_argument("--qsa31-frontier", type=Path)
    parser.add_argument("--qsa31-certificate", type=Path)
    parser.add_argument("--qsa31-baseline", type=Path)
    parser.add_argument("--head-certificate", type=Path)
    parser.add_argument("--head-baseline", type=Path)
    parser.add_argument("--score-window-baseline", type=Path)
    parser.add_argument("--early-gdn-baseline", type=Path)
    parser.add_argument("--gdn-state-baseline", type=Path)
    parser.add_argument("--hc0-window-baseline", type=Path)
    parser.add_argument("--hc0-operand-baseline", type=Path)
    parser.add_argument("--hc0-causal-certificate", type=Path)
    parser.add_argument("--early-carry-ple-baseline", type=Path)
    parser.add_argument("--hc0-causal-baseline", type=Path)
    parser.add_argument("--ple-causal-certificate", type=Path)
    parser.add_argument("--ple-causal-baseline", type=Path)
    args = parser.parse_args()
    previous = read(args.previous) if args.previous else None
    print(json.dumps(assess(args.run, read(args.mixed), read(args.decoder), read(args.block3),
                            read(args.certificate), previous, read(args.gdn4) if args.gdn4 else None,
                            read(args.frontier) if args.frontier else None,
                            read(args.carry_frontier) if args.carry_frontier else None,
                            read(args.hc_frontier) if args.hc_frontier else None,
                            read(args.hc_causal_frontier) if args.hc_causal_frontier else None,
                            read(args.hc_certificate) if args.hc_certificate else None,
                            read(args.block15_frontier) if args.block15_frontier else None,
                            read(args.qsa15_out_frontier) if args.qsa15_out_frontier else None,
                            read(args.qsa15_out_certificate) if args.qsa15_out_certificate else None,
                            read(args.block17_frontier) if args.block17_frontier else None,
                            read(args.block16_frontier) if args.block16_frontier else None,
                            read(args.gdn16_frontier) if args.gdn16_frontier else None,
                            read(args.gdn16_certificate) if args.gdn16_certificate else None,
                            read(args.block19_frontier) if args.block19_frontier else None,
                            qsa19_certificate=read(args.qsa19_certificate) if args.qsa19_certificate else None,
                            qsa19_baseline=read(args.qsa19_baseline) if args.qsa19_baseline else None,
                            block22_frontier=read(args.block22_frontier) if args.block22_frontier else None,
                            carry20_21_frontier=read(args.carry20_21_frontier) if args.carry20_21_frontier else None,
                            capture_frontier=read(args.capture_frontier) if args.capture_frontier else None,
                            gdn21_certificate=read(args.gdn21_certificate) if args.gdn21_certificate else None,
                            gdn21_baseline=read(args.gdn21_baseline) if args.gdn21_baseline else None,
                            gdn22_frontier=read(args.gdn22_frontier) if args.gdn22_frontier else None,
                            gdn22_certificate=read(args.gdn22_certificate) if args.gdn22_certificate else None,
                            gdn22_baseline=read(args.gdn22_baseline) if args.gdn22_baseline else None,
                            gdn22_out_certificate=read(args.gdn22_out_certificate) if args.gdn22_out_certificate else None,
                            gdn22_out_baseline=read(args.gdn22_out_baseline) if args.gdn22_out_baseline else None,
                            block23_24_frontier=read(args.block23_24_frontier) if args.block23_24_frontier else None,
                            gdn24_frontier=read(args.gdn24_frontier) if args.gdn24_frontier else None,
                            gdn24_certificate=read(args.gdn24_certificate) if args.gdn24_certificate else None,
                            gdn24_baseline=read(args.gdn24_baseline) if args.gdn24_baseline else None,
                            tail_carry_frontier=read(args.tail_carry_frontier) if args.tail_carry_frontier else None,
                            qsa31_frontier=read(args.qsa31_frontier) if args.qsa31_frontier else None,
                            qsa31_certificate=read(args.qsa31_certificate) if args.qsa31_certificate else None,
                            qsa31_baseline=read(args.qsa31_baseline) if args.qsa31_baseline else None,
                            head_certificate=read(args.head_certificate) if args.head_certificate else None,
                            head_baseline=read(args.head_baseline) if args.head_baseline else None,
                            score_window_baseline=read(args.score_window_baseline) if args.score_window_baseline else None,
                            early_gdn_baseline=read(args.early_gdn_baseline) if args.early_gdn_baseline else None,
                            gdn_state_baseline=read(args.gdn_state_baseline) if args.gdn_state_baseline else None,
                            hc0_window_baseline=read(args.hc0_window_baseline) if args.hc0_window_baseline else None,
                            hc0_operand_baseline=read(args.hc0_operand_baseline) if args.hc0_operand_baseline else None,
                            hc0_causal_certificate=read(args.hc0_causal_certificate) if args.hc0_causal_certificate else None,
                            hc0_causal_baseline=read(args.hc0_causal_baseline) if args.hc0_causal_baseline else None,
                            early_carry_ple_baseline=read(args.early_carry_ple_baseline) if args.early_carry_ple_baseline else None,
                            ple_causal_certificate=read(args.ple_causal_certificate) if args.ple_causal_certificate else None,
                            ple_causal_baseline=read(args.ple_causal_baseline) if args.ple_causal_baseline else None),
                     indent=2))

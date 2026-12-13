"""Audit the staged layer-five causal serving test against the frozen capture."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_grouped_wire import comparisons
from assess_layer3_qsa_family import STAGES, groups
from layer5_staged_live import read_reference

SCHEDULE = ((2164, 0), (2164, 0), (2164, 0), (2168, 4), (2292, 128), (2292, 128))


def compare_wires(run, frozen, mode):
    solo = json.loads((run / "solo/0.json").read_bytes())["focal"]
    changes = []
    for wave, (rows, _) in enumerate(SCHEDULE):
        arm, repeat = ("solo", wave) if wave < 3 else ("grouped", wave - 3)
        path = Path(arm) / f"{repeat}.json"
        current, stock = [json.loads((root / path).read_bytes()) for root in (run, frozen)]
        if mode == "noop" or rows == 2168:
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError(f"frozen wire changed at wave {wave}")
        if "peer" in stock and current["peer"] != stock["peer"]:
            raise ValueError(f"peer response changed at wave {wave}")
        changes.append({"wave": wave, "rows": rows, "focal_vs_stock":
                        comparisons([(stock["focal"], current["focal"])])[0],
                        "focal_vs_solo": comparisons([(solo, current["focal"])])[0]})
    return changes


def assess(run, frozen, mode, *, site="attention", reference_hash=None):
    observations = run / "observations"
    prefix, layer, family, panel_width = {
        "attention": ("layer5-staged", 5, "attention", 6),
        "mlp": ("layer5-mlp-staged", 5, "mlp", 6),
        "layer6-attention": ("layer6-attention-staged", 6, "attention", 9),
        "layer6-mlp": ("layer6-mlp-staged", 6, "mlp", 6),
        "layer7-attention": ("layer7-attention-staged", 7, "attention", 9),
        "layer8-attention": ("layer8-attention-staged", 8, "attention", 9),
        "layer9-attention": ("layer9-attention-staged", 9, "attention", 9),
        "layer10-attention": ("layer10-attention-staged", 10, "attention", 9),
        "layer12-attention": ("layer12-attention-staged", 12, "attention", 9),
        "layer11-attention": ("layer11-attention-staged", 11, "attention", 9),
        "layer9-mlp": ("layer9-mlp-staged", 9, "mlp", 6),
        "layer12-mlp": ("layer12-mlp-staged", 12, "mlp", 6),
        "layer11-mlp": ("layer11-mlp-staged", 11, "mlp", 6),
        "layer10-mlp": ("layer10-mlp-staged", 10, "mlp", 6),
        "layer8-mlp": ("layer8-mlp-staged", 8, "mlp", 6),
        "layer7-mlp": ("layer7-mlp-staged", 7, "mlp", 6),
    }[site]
    expected = observations / f"{prefix}-reference.json"
    if site != "attention" and not reference_hash:
        raise ValueError("missing sealed HC-up reference identity")
    reference = {"expected_sha256": reference_hash} if reference_hash else {}
    admissible_changes = {
        "attention": ("entry",),
        "layer6-attention": ("entry",),
        "layer7-attention": ("entry",),
        "layer8-attention": ("entry",),
        "layer9-attention": ("entry",),
        "layer10-attention": ("entry",),
        "layer11-attention": ("entry",),
        "layer12-attention": ("entry",),
        "layer8-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer9-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer12-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer11-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer10-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer7-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "layer6-mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
        "mlp": ("entry", "attention-input", "attention-output", "mlp-hc-residual", "mlp-hc-injection"),
    }
    report = {"run": run.name, "frozen": frozen.name, "mode": mode, "site": site,
              "wires": compare_wires(run, frozen, mode), "ranks": []}
    for rank in (0, 1):
        receipts = sorted(observations.glob(f"{prefix}-rank{rank}-*.json"))
        if len(receipts) != len(SCHEDULE):
            raise ValueError(f"incomplete staged receipt set for rank {rank}")
        if site == "mlp":
            gdn = f"layer5-mixed-gdn-rank-{rank}.jsonl"
            if read_lines(run, gdn) != read_lines(frozen, gdn):
                raise ValueError("MLP intervention changed the upstream layer-five GDN trace")
        if site in ("layer6-mlp", "layer7-attention", "layer7-mlp"):
            for stem in ("layer6-mixed-gdn", "layer6-gdn-qkvz-intervention"):
                name = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, name) != read_lines(frozen, name):
                    raise ValueError("HC intervention changed the qualified upstream GDN evidence")
        if site == "layer7-mlp":
            for name in (f"qsa-family-layer7-rank-{rank}.jsonl", f"layer7-qkv-candidate-rank{rank}.jsonl"):
                if read_lines(run, name) != read_lines(frozen, name):
                    raise ValueError("MLP intervention changed preceding layer-seven QSA evidence")
        if layer == 8:
            for leaf in (f"layer7-moe-rank-{rank}.jsonl",
                         f"layer7-moe-projection-intervention-rank-{rank}.jsonl",
                         f"qsa-family-layer7-rank-{rank}.jsonl"):
                if read_lines(run, leaf) != read_lines(frozen, leaf):
                    raise ValueError("layer-eight intervention changed preceding layer-seven evidence")
        if layer == 9:
            for stem in ("layer8-moe", "layer8-moe-projection-intervention",
                         "layer8-mixed-gdn", "layer8-gdn-qkvz-intervention"):
                leaf = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, leaf) != read_lines(frozen, leaf):
                    raise ValueError("layer-nine intervention changed the preceding layer-eight evidence")
        if layer in (10, 11):
            for stem in ("moe", "moe-projection-intervention", "mixed-gdn", "gdn-qkvz-intervention"):
                leaf = f"layer{layer - 1}-{stem}-rank-{rank}.jsonl"
                if read_lines(run, leaf) != read_lines(frozen, leaf):
                    raise ValueError("HC intervention changed the preceding layer evidence")
        if layer == 12:
            for stem in ("layer11-moe", "layer11-moe-projection-intervention", "qsa-family-layer11"):
                name = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, name) != read_lines(frozen, name):
                    raise ValueError("layer-twelve HC intervention changed the preceding layer")
        if site == "layer11-mlp":
            for name in (f"qsa-family-layer11-rank-{rank}.jsonl",
                         f"layer11-qkv-candidate-rank{rank}.jsonl"):
                if read_lines(run, name) != read_lines(frozen, name):
                    raise ValueError("layer-eleven MLP intervention changed preceding QSA evidence")
        if site in ("layer8-mlp", "layer9-mlp", "layer10-mlp", "layer12-mlp"):
            for stem in (f"layer{layer}-mixed-gdn", f"layer{layer}-gdn-qkvz-intervention"):
                name = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, name) != read_lines(frozen, name):
                    raise ValueError("layer-eight MLP intervention changed preceding GDN evidence")
        if layer == 7:
            for wave in (4, 5):
                path = Path("observations") / f"layer6-weight-substitution-rank{rank}-wave{wave}.json"
                if (run / path).read_bytes() != (frozen / path).read_bytes():
                    raise ValueError("layer-seven intervention changed preceding MoE weight readback")
        name = f"{family}-family-layer{layer}-rank-{rank}.jsonl"
        current, stock = [groups(read_lines(root, name), panel_width)
                          for root in (run, frozen)]
        name = f"mixed-boundary-rank-{rank}.jsonl"
        decoder, frozen_decoder = [groups(read_lines(root, name), 280)
                                   for root in (run, frozen)]
        if len(decoder) != len(SCHEDULE) or len(frozen_decoder) != len(SCHEDULE):
            raise ValueError("incomplete decoder history")
        qsa_panels = None
        if site == "layer11-attention":
            name = f"qsa-family-layer11-rank-{rank}.jsonl"
            qsa_panels, qsa_control = [
                groups(read_lines(root, name), len(STAGES)) for root in (run, frozen)
            ]
            if len(qsa_panels) != len(SCHEDULE) or len(qsa_control) != len(SCHEDULE):
                raise ValueError("incomplete layer 11 QSA history")
        details = []
        for wave, (path, history, baseline, (rows, start)) in enumerate(
            zip(receipts, current, stock, SCHEDULE, strict=True)
        ):
            event = json.loads(path.read_bytes())
            status = "stock-bypass" if rows == 2168 else mode
            if (event["rank"], event["event"], event["rows"], event["start"],
                event["mode"], event["status"]) != (rank, wave, rows, start, mode, status):
                raise ValueError(f"staged receipt ownership mismatch at rank {rank} wave {wave}")
            if rows == 2168:
                if event["packed_before"] != event["packed_after"]:
                    raise ValueError("short-peer packed bypass changed")
            else:
                _, plan, check = read_reference(expected, rank, rows, start, **reference)
                focal = check["focal_candidate_sha256"] if mode == "candidate" else plan["gate_sha256"]
                if (event["candidate"] != check["packed_candidate_sha256"]
                        or event["stock_focal"] != plan["gate_sha256"]
                        or event["focal_after"] != focal or event["workspace_bytes"] > 48 << 20):
                    raise ValueError("staged receipt failed sealed reference or workspace check")
            expected_stages = ("combine-combined", "combine-normalized", "combine-down",
                               "combine-silu", "combine-up", "combine-output")
            if site in ("layer6-attention", "layer7-attention", "layer8-attention", "layer9-attention", "layer10-attention", "layer11-attention", "layer12-attention"):
                expected_stages = ("entry", "pending-output", "pending-injection") + expected_stages
            if (tuple(row["stage"] for row in baseline) != expected_stages
                    or tuple(row["stage"] for row in history) != expected_stages):
                raise ValueError("HC combine stage sequence differs")
            deltas = {a["stage"]: len(compare_history(a, b, span=2164))
                      for a, b in zip(baseline, history, strict=True)}
            downstream = deltas.pop("combine-output")
            if any(deltas.values()) or (status != "candidate" and downstream):
                raise ValueError("frozen stock history changed")
            first_change = None
            for before, after in zip(frozen_decoder[wave], decoder[wave], strict=True):
                key = before["layer"], before["stage"]
                if key != (after["layer"], after["stage"]):
                    raise ValueError("decoder operation order changed")
                if before != after:
                    if status != "candidate" or key[0] < layer or (key[0] == layer and key[1] in admissible_changes[site]):
                        raise ValueError(f"frozen decoder control changed at {key}")
                    if first_change is None:
                        first_change = key
            event["first_decoder_change_vs_stock"] = first_change
            cross_placement = {}
            for solo, mixed in zip(decoder[0], decoder[wave], strict=True):
                if "history" in solo:
                    key = f'{solo["layer"]}:{solo["stage"]}'
                    cross_placement[key] = len(compare_history(solo, mixed, span=2164))
            event["first_decoder_history_difference_vs_solo"] = next(
                (key for key, count in cross_placement.items() if count), None
            )
            if layer in (6, 7, 8, 9, 10, 11, 12):
                event["first_sampled_decoder_difference_vs_solo"] = next(
                    (f'{solo["layer"]}:{solo["stage"]}'
                     for solo, mixed in zip(decoder[0], decoder[wave], strict=True)
                     if solo["row_sha256"] != mixed["row_sha256"]),
                    None,
                )
            event[f"layer{layer}_decoder_history_difference_vs_solo"] = {
                key: count for key, count in cross_placement.items() if key.startswith(f"{layer}:")
            }
            event["combine_output_changed_blocks_vs_stock"] = downstream
            event["combine_output_changed_blocks_vs_solo"] = len(
                compare_history(current[0][-1], history[-1], span=2164)
            )
            if qsa_panels is not None:
                panel = qsa_panels[wave]
                if tuple(record["stage"] for record in panel) != STAGES or any(
                    (record["rank"], record["layer"], record["rows"]) != (rank, layer, rows)
                    for record in panel
                ):
                    raise ValueError("layer 11 QSA ownership or order changed")
                boundary = {record["stage"]: record["history"] for record in decoder[wave]
                            if record["layer"] == layer and record["stage"] in
                            ("attention-input", "attention-output")}
                if (panel[0]["history"], panel[-1]["history"]) != (
                    boundary["attention-input"], boundary["attention-output"]
                ):
                    raise ValueError("layer 11 QSA trace disagrees with the decoder")
                if status != "candidate" and panel != qsa_control[wave]:
                    raise ValueError("frozen layer 11 QSA control changed")
                event["layer11_qsa_changed_blocks_vs_solo"] = {
                    solo["stage"]: len(compare_history(solo, mixed, span=2164))
                    for solo, mixed in zip(qsa_panels[0], panel, strict=True)
                }
            details.append(event)
        report["ranks"].append({"rank": rank, "receipts": details})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("mode", choices=("noop", "candidate"))
    parser.add_argument("--site", choices=("attention", "mlp", "layer6-attention", "layer6-mlp", "layer7-attention", "layer7-mlp", "layer8-attention", "layer8-mlp", "layer9-attention", "layer9-mlp", "layer10-attention", "layer10-mlp", "layer11-attention", "layer11-mlp", "layer12-attention", "layer12-mlp"), default="attention")
    parser.add_argument("--reference-sha256")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.mode, site=args.site,
                            reference_hash=args.reference_sha256), indent=2))

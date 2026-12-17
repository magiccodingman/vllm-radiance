"""Grade a certified projection on the corrected writer's native consumer trajectory."""

import argparse
import json
from pathlib import Path

import torch

from assess_heldout_block4_canonical import (
    grade_block6_mlp, grade_block7_boundaries, grade_block7_qsa, grade_gdn_frontier,
)
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_writer_gdn5_apply import grade


def assess(root, state_control, writer_control, checkpoint, *, qsa7_writer=False, layer6_plan=None, layer6_state_control=None, layer6_writer_control=None, layer6_output_control=None, block6_mlp_control=None, qsa7_query_control=None, qsa7_output=False):
    torch.set_num_threads(2)
    observer = root / "panel-1/observer"
    placements, receipt = assessed_placements(observer)
    report = grade(root, writer_control, native_consumers=True, qsa7_writer=qsa7_writer)
    ranks = {int(rank): cases for rank, cases in report["ranks"].items()}
    grade_gdn_frontier(observer, placements, checkpoint, ranks, applied=True, state_control=state_control)
    if layer6_plan is not None:
        layer6_plan.mkdir(mode=0o700)
        grade_gdn_frontier(observer, placements, checkpoint, ranks, plan_dir=layer6_plan, layer=6)
    if layer6_state_control is not None:
        grade_gdn_frontier(observer, placements, checkpoint, ranks, applied=True,
                           state_control=layer6_state_control, layer=6)
    if layer6_writer_control is not None:
        grade_layer6_writer(observer, placements, ranks, layer6_writer_control)
    if layer6_output_control is not None:
        grade_gdn_frontier(observer, placements, checkpoint, ranks, layer=6, projection_kinds=("out",),
                           state_control=layer6_output_control, output_applied=True)
        grade_state_writer_batch(observer, placements, ranks, layer6_output_control)
    if block6_mlp_control is not None:
        grade_block6_mlp(observer, placements, checkpoint, ranks, block6_mlp_control, None, True)
    if qsa7_query_control is not None:
        grade_block7_boundaries(observer, placements, ranks)
        grade_block7_qsa(observer, placements, checkpoint, ranks, qsa7_query_control, projection_applied=True,
                         output_projection_applied=qsa7_output)
    if qsa7_output:
        from assess_heldout_dictionary_gdn_candidate import fingerprint

        sites = ("layer8.input", "layer8.carried_block", "layer8.carried_injection", "layer8.attention_input",
                 "gdn8.qkv", "gdn8.conv", "gdn8.recurrent", "gdn8.normalized", "gdn8.out_reduced",
                 *(f"mlp_hc8.{kind}" for kind in ("residual_in", "block_in", "injection_in", "residual_out",
                                                   "norm", "down_packed", "silu", "up")),
                 "layer8.mlp_input", "layer8.mlp_result", "exit.08.block")
        solo_step, solo_slot, _ = placements[0]
        for rank, cases in ranks.items():
            baseline = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in sites}
            for (step, slot, _), case in zip(placements, cases, strict=True):
                case["block8_hc_frontier"] = {
                    site: [46 + i for i, (a, b) in enumerate(zip(
                        hashes, fingerprint(observer, rank, step, slot, site), strict=True)) if a != b]
                    for site, hashes in baseline.items()
                }
    report["sealed_placements"] = receipt
    return report


def grade_layer6_writer(observer, placements, ranks, control):
    from assess_heldout_dictionary_gdn_candidate import fingerprint
    from assess_heldout_qsa7 import capture
    from assess_successor_stock_holdout import read
    from replay_qkvz_family import sha

    old = control / "panel-1/observer"
    before, _ = assessed_placements(old)
    writer_plan = read(observer / "writer-gdn6-rank1.manifest")
    for rank, cases in ranks.items():
        consumer_plan = read(observer / f"block6-qkvz-rank{rank}.manifest")
        solo_step, solo_slot, _ = placements[0]
        for (step, slot, rows), (old_step, old_slot, old_rows), case in zip(
                placements, before, cases, strict=True):
            if (slot, rows) != (old_slot, old_rows):
                raise ValueError("Block 6 writer comparison left its sealed consumer geometry")
            producer_path = observer / f"writer-gdn6-apply-rank-{rank}-step-{step - 1:03}.json"
            if rank == 1:
                expected = dict(rank=1, step=step - 1, reference_step=old_step - 1, slot=slot,
                                positions=[44], canonical_sha256=writer_plan["canonical_sha256"], peers_exact=True)
                if read(producer_path) != expected:
                    raise ValueError("Block 6 writer correction left the certified producer row")
            elif producer_path.exists():
                raise ValueError("Block 6 writer correction reached uncertified rank zero")
            _, frame = capture(observer, rank, step, slot, rows, consumer_plan["weight_sha256"],
                               family="block6", kind="qkvz")
            frozen_arm = dict(slot=slot, rows=rows, stock_sha256=sha(frame["stock"]))
            if sha(frame["input"]) != consumer_plan["input_sha256"] or frozen_arm not in consumer_plan["arms"]:
                raise ValueError("Block 6 consumer projection left the certified inputs")
            path = f"dictionary-gdn6-qkvz-apply-rank-{rank}-step-{step:03}.json"
            if read(observer / path) != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                            canonical_sha256=consumer_plan["canonical_sha256"],
                                            stock_sha256=frozen_arm["stock_sha256"]):
                raise ValueError("Block 6 consumer correction did not authenticate")
            path = f"dictionary-gdn6-state-rank-{rank}-step-{{:03}}.json"
            current, prior = [read(directory / path.format(number))
                              for directory, number in ((observer, step), (old, old_step))]
            fields = ("accepted", "history_sha256", "recurrent_sha256")
            changes = {}
            for site in ("gdn6.qkv", "gdn6.conv", "gdn6.recurrent", "gdn6.normalized",
                         "gdn6.out_local", "gdn6.out_reduced", "exit.06.block"):
                active = fingerprint(observer, rank, step, slot, site)
                solo = fingerprint(observer, rank, solo_step, solo_slot, site)
                baseline = fingerprint(old, rank, old_step, old_slot, site)
                changes[site] = {
                    label: [46 + i for i, (a, b) in enumerate(zip(active, ref, strict=True)) if a != b]
                    for label, ref in (("from_solo", solo), ("from_frozen", baseline))
                }
            case["layer6_writer_effect"] = dict(
                state_unchanged_from_frozen={key: current[key] == prior[key] for key in fields},
                consumer_projection_authenticated=True, changes=changes,
            )


def grade_state_writer_batch(observer, placements, ranks, control):
    from assess_successor_stock_holdout import read

    before, _ = assessed_placements(control / "panel-1/observer")
    for rank, cases in ranks.items():
        plans = {layer: read(observer / f"writer-gdn{layer}-rank{rank}.manifest") for layer in (8, 9)}
        for (step, slot, rows), (old_step, old_slot, old_rows), case in zip(
                placements, before, cases, strict=True):
            if (rows, slot) != (old_rows, old_slot):
                raise ValueError("batched state writer comparison left the sealed placements")
            evidence = {}
            for layer, plan in plans.items():
                path = observer / f"writer-gdn{layer}-apply-rank-{rank}-step-{step - 1:03}.json"
                receipt = read(path)
                if receipt != dict(rank=rank, step=step - 1, reference_step=old_step - 1, slot=slot,
                                   positions=plan["positions"], canonical_sha256=plan["canonical_sha256"],
                                   peers_exact=True):
                    raise ValueError(f"GDN{layer} writer intervention left its certified scope")
                evidence[layer] = receipt
            case["state_writer_applications"] = evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("state_control", type=Path)
    parser.add_argument("writer_control", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--qsa7-writer", action="store_true")
    parser.add_argument("--layer6-plan", type=Path)
    parser.add_argument("--layer6-state-control", type=Path)
    parser.add_argument("--layer6-writer-control", type=Path)
    parser.add_argument("--layer6-output-control", type=Path)
    parser.add_argument("--block6-mlp-control", type=Path)
    parser.add_argument("--qsa7-query-control", type=Path)
    parser.add_argument("--qsa7-output", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.state_control, args.writer_control,
                            args.checkpoint, qsa7_writer=args.qsa7_writer, layer6_plan=args.layer6_plan,
                            layer6_state_control=args.layer6_state_control,
                            layer6_writer_control=args.layer6_writer_control,
                            layer6_output_control=args.layer6_output_control,
                            block6_mlp_control=args.block6_mlp_control, qsa7_query_control=args.qsa7_query_control, qsa7_output=args.qsa7_output), indent=2))

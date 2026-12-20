"""Assess the guarded held-out norm replacement against both authenticated arms."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows as gdn_rows
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, selected_sites
from assess_qwen38_holdout_mlp_bridge import ORDER, focal, read
from assess_qwen38_native_verifier import load_steps


def json_file(path):
    return json.loads(path.read_text())


def grade(root, reference):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = json_file(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint restoration failed")
    candidate_wire, frozen_wire = (json_file(path / "mtp.json") for path in (root, reference))
    fields = ("mode", "fixture", "prefix_tokens", "prefix_digest", "initial_position")
    require(all(candidate_wire[key] == frozen_wire[key] for key in fields)
            and frozen_wire["frozen_wire"] and not candidate_wire["frozen_wire"],
            "wire reference changed")
    old_arms, new_arms = (wire["arms"] for wire in (frozen_wire, candidate_wire))
    require([arm["marked"] for arm in old_arms] == [False, True, False]
            and [arm["marked"] for arm in new_arms] == [False, True, False]
            and all(old == {k: v for k, v in new.items() if k != "matches_stock_wire"}
                    for old, new in zip(old_arms, new_arms, strict=True))
            and all(new_arms[i]["matches_stock_wire"] for i in (0, 2)),
            "control wires or scheduler counters changed")

    report = []
    for rank in (0, 1):
        event = json_file(root / "capture" / "mtp" / f"heldout-mlp-bridge-rank{rank}.json")
        packet = event["positions"]
        bridge = event["bridge"]
        require((event["rank"], event["step"], packet) == (rank, 1, [12, 13, 14, 15])
                and tuple(bridge) == (*ORDER[:2], "norm-intervention", *ORDER[2:]), "wrong intervention site")
        serial, stock = (read(reference, role, rank, 12) for role in ("control", "mtp"))
        observed = {stage: focal(bridge[stage], 0, packet) for stage in ORDER}
        require(bridge["norm-intervention"] == {
            "rank": rank, "position": 12, "peers_exact": True, "residual_exact": True,
            "output": serial["post-attention-norm-output"][0],
        } and all(observed[key] == stock[key] for key in ORDER[:2]),
            "operands, stock output, or reference substitution changed")

        arms = [(reference, "control"), (reference, "mtp"), (root, "mtp")]
        traces = [load_steps(path, mode, rank) for path, mode in arms]
        frames = [read_frames(path, mode, rank) for path, mode in arms]
        require(traces[1][0] == traces[2][0] and frames[1][0] == frames[2][0],
                "untouched initial verifier trace changed")
        rows = [packet_steps[1]["rows"][0] for packet_steps in traces]
        require(all(row["position"] == 12 and row["token"] == rows[0]["token"] for row in rows),
                "candidate and references lack a common token history")
        serial_frame, stock_frame, candidate_frame = (
            normalized_frame(frame[1], 12) for frame in frames
        )
        require(list(candidate_frame["layers"]) == list(range(64))
                and candidate_frame["layers"][0] == stock_frame["layers"][0]
                and candidate_frame["embedding"] == stock_frame["embedding"],
                "upstream layer or embedding changed")
        unequal = [layer for layer, value in candidate_frame["layers"].items()
                   if value != serial_frame["layers"][layer]]
        sites = [selected_sites(gdn_rows(path, mode, rank, layer=2)[1], 12)
                 for path, mode in arms]
        require(all(set(STAGES).issubset(site) for site in sites), "incomplete layer-two GDN trace")
        stage_exact = {stage: sites[2][stage] == sites[0][stage] for stage in STAGES}
        conv_operands = [site["convolution_operands"] for site in sites]
        require(all(len(values) == 3 for values in conv_operands),
                "incomplete layer-two convolution operands")
        report.append(dict(rank=rank, position=12,
                           layer_two_convolution_operands_exact={
                               key: a == b for key, a, b in
                               zip(("history", "weight", "bias"), conv_operands[0],
                                   conv_operands[2], strict=True)},

                           layer_two_gdn_exact=stage_exact,
                           first_unequal_gdn_stage=next(
                               (stage for stage in STAGES if not stage_exact[stage]), None),

                           mlp_input_exact=observed["mlp-input"] == serial["mlp-input"],
                           mlp_output_exact=observed["mlp-output"] == serial["mlp-output"],
                           first_unequal_layer=unequal[0] if unequal else None,
                           unequal_layer_count=len(unequal),
                           hidden_exact=rows[2]["hidden_sha256"] == rows[0]["hidden_sha256"],
                           logits_exact=rows[2]["logits_sha256"] == rows[0]["logits_sha256"],
                           stock_logits_exact=rows[1]["logits_sha256"] == rows[0]["logits_sha256"]))
    return dict(run=root.name, reference=reference.name, restored_stream=stream,
                marked_wire_exact_to_stock=new_arms[1]["matches_stock_wire"], ranks=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

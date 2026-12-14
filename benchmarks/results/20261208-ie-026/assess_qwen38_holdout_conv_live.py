"""Measure downstream effects of a guarded held-out convolution substitution."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_family import compare, frame
from assess_qwen38_holdout_gdn0 import STAGES, selected_sites
from assess_qwen38_native_verifier import load_steps


def grade(root, stock, joint=False, layer=0, reuse_verifier=False, verifier_ref=None, successor=None):
    verifier_ref = verifier_ref or stock
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded run did not exit cleanly")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    wire, frozen = (json.loads((p / "control.json").read_bytes()) for p in (root, stock))
    require(all(wire[k] == frozen[k] for k in
                ("mode", "fixture", "prefix_tokens", "prefix_digest", "initial_position"))
            and [row["marked"] for row in wire["arms"]] == [False, True, False]
            and all(not any(row["metrics"].values()) for row in wire["arms"])
            and wire["arms"][0]["matches_stock_wire"] and wire["arms"][2]["matches_stock_wire"],
            "stock wire brackets changed")
    position = wire["initial_position"] + 1
    require(position == 12, "wrong live intervention context")
    if successor is not None:
        require(joint and successor == layer + 1, "successor requires a matched joint predecessor")
    reports = []
    for rank in (0, 1):
        lanes = ((stock, "control"), (root, "control"), (verifier_ref, "mtp"))
        base, candidate, verifier = (load_steps(p, mode, rank) for p, mode in lanes)
        frames = [read_frames(p, mode, rank) for p, mode in lanes]
        require(base[0] == candidate[0]
                and normalized_frame(frames[0][0], position - 1) == normalized_frame(frames[1][0], position - 1),
                "intervention changed the preceding raw trace")
        target_rows = [s[1]["rows"][0] for s in (base, candidate, verifier)]
        require(all(r["position"] == position and r["token"] == target_rows[0]["token"] for r in target_rows),
                "intervention did not preserve matched focal history")
        gdn = [rows(p, mode, rank, layer=layer) for p, mode in lanes]
        applied = [step for step, frame in gdn[1].items()
                   if frame["states"].get("heldout_conv_applied") is True]
        require(applied == [1], "intervention was absent or applied outside its focal row")
        joint_steps = [step for step, frame in gdn[1].items()
                       if frame["states"].get("heldout_recurrent_applied") is True]
        require(joint_steps == ([1] if joint else []), "wrong focal recurrence intervention")
        sites = [selected_sites(rows_by_step[1], position) for rows_by_step in gdn]
        require(all(set(STAGES).issubset(arm) and "convolution_operands" in arm for arm in sites),
                "missing measured convolution or recurrent boundary")
        require(sites[0]["convolution_operands"] == sites[1]["convolution_operands"] == sites[2]["convolution_operands"],
                "convolution operand custody changed")
        require(sites[0]["convolution_split"] != sites[2]["convolution_split"]
                and sites[1]["convolution_split"] == sites[2]["convolution_split"],
                "intervention did not reproduce the grouped convolution")
        left, right = (normalized_frame(frame[1], position)["layers"] for frame in frames[1:])
        require(list(left) == list(right) == list(range(64)), "decoder inventory changed")
        if layer:
            require(all(left[i] == right[i] for i in range(layer)),
                    "intervention changed a previously matched decoder layer")
            if not reuse_verifier:
                for prefix in ("rank", "layers-rank"):
                    name = f"{prefix}{rank}.jsonl"
                    require((root / "capture" / "mtp" / name).read_bytes()
                            == (verifier_ref / "capture" / "mtp" / name).read_bytes(),
                            "held-out MTP trace changed")
        stages = {stage: sites[1][stage] == sites[2][stage] for stage in STAGES}
        if joint:
            require(stages["core"], "guarded recurrence did not reproduce the observed core")
        reports.append({"rank": rank, "position": position, "logical_cache_update_verified": True,
                        "stages_exact_to_mtp": stages,
                        "first_unequal_decoder_layer": next((layer for layer in left if left[layer] != right[layer]), None),
                        "logits_exact_to_mtp": target_rows[1]["logits_sha256"] == target_rows[2]["logits_sha256"],
                        "logits_changed_from_stock": target_rows[1]["logits_sha256"] != target_rows[0]["logits_sha256"]})
        if successor is not None:
            require(left[layer] == right[layer], "joint predecessor remains unequal")
            reports[-1]["successor"] = {
                "layer": successor,
                **compare(frame(root / "capture" / "control", rank, successor, "control"),
                          frame(verifier_ref / "capture" / "mtp", rank, successor, "mtp")),
            }
    return {"run": root.name, "stock_run": stock.name, "wire": wire,
            **({"layer": layer} if layer else {}),
            **({"reused_verifier": stock.name} if reuse_verifier else {}),
            **({"joint_recurrence_verified": True} if joint else {}),
            "restored_stream": stream, "ranks": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--layer", type=int, choices=(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17), default=0)
    parser.add_argument("--reuse-verifier", action="store_true")
    parser.add_argument("--verifier-ref", type=Path)
    parser.add_argument("--successor", type=int)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

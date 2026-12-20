"""Grade the layer-eleven replay and consecutive third-block state carry."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from assess_qwen38_later_attention_pair import read_observation
from assess_qwen38_native_verifier import load_steps


def read(path):
    return json.loads(path.read_bytes())


def grade(root, frozen):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    for mode in ("control", "mtp"):
        current, prior = (read(path / f"{mode}.json") for path in (root, frozen))
        require(current.keys() == prior.keys()
                and all(current[key] == prior[key] for key in prior if key != "arms"),
                "wire metadata changed")
        before, marked, after = current["arms"]
        require([before, after] == [prior["arms"][0], prior["arms"][2]]
                and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
                "unmarked or scheduler controls changed")
    results = []
    for rank in (0, 1):
        for mode in ("control", "mtp"):
            current, old = (load_steps(path, mode, rank) for path in (root, frozen))
            frames, prior = (read_frames(path, mode, rank) for path in (root, frozen))
            require(current[0] == old[0] and frames[0] == prior[0]
                    and current[1]["rows"][0] == old[1]["rows"][0]
                    and normalized_frame(frames[1], 12) == normalized_frame(prior[1], 12),
                    "historical focal row or prefix changed")

        serial = read_observation(frozen, "control", 11, 13, rank)
        shadow = read_observation(frozen, "mtp", 11, 13, rank)
        live = read_observation(root, "mtp", 11, 13, rank)
        require(live["qkv"] == shadow["qkv"]
                and {key: val for key, val in live["core"].items() if key != "applied"} == shadow["core"]
                and live["core"]["applied"] == {"output": serial["core"]["output"], "unowned_rows_exact": True},
                "layer-eleven replay violated the frozen input or output")
        carries = []
        for layer in (8, 9, 10):
            left, right = (rows(root, role, rank, layer=layer) for role in ("control", "mtp"))
            late, packet = left[3], right[1]
            require(late["positions"] == [14] and packet["positions"] == [12, 13, 14, 15]
                    and late["states"]["shared_serial_verify_applied"],
                    "missing position-14 serial route")
            a, b = (selected_sites(frame, 14) for frame in (late, packet))
            entry = late["states"]["serial_verify"]
            after = late["states"]["later_serial_exit"]
            slots = packet["states"]["later_packet_exit"]["recurrent_slots"]
            require(len(slots) == 4 and len(entry["recurrent_slots"]) == len(after["recurrent_slots"]) == 1,
                    "unexpected recurrence inventory")
            carries.append({
                "layer": layer, "stages_exact": {stage: a[stage] == b[stage] for stage in STAGES},
                "convolution_operands_exact": a["convolution_operands"] == b["convolution_operands"],
                "convolution_history_carry_exact": after["conv_slot"] == selected_sites(packet, 15)["convolution_operands"][0],
                "recurrent_entry_exact": entry["recurrent_slots"][0] == slots[1],
                "recurrent_exit_exact": after["recurrent_slots"][0] == slots[2],
            })
        results.append({"rank": rank, "position13_layer11_projection_exact": live["output"]["output"] == serial["output"]["output"],
                        "position14_third_gdn": carries, "decoder": compare(root, 11, rank)["rows"][2:]})
    return {"run": root.name, "reference": frozen.name, "restored_stream": stream, "ranks": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

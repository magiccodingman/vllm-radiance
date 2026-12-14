"""Verify row 13 GDN state carry and row 14 layer-seven attention custody."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from assess_qwen38_native_verifier import load_steps
from stage_qwen38_later_third_gdn import FOURTH, THIRD


def read(path):
    return json.loads(path.read_bytes())


def grade(root, control, verifier, *, fourth=False):
    layers = FOURTH if fourth else THIRD
    attention_layer = 11 if fourth else 7
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    require((root / "mtp.json").read_bytes() == (verifier / "mtp.json").read_bytes(),
            "passive verifier wire changed")
    current, prior = (read(run / "control.json") for run in (root, control))
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "serial wire identity changed")
    before, marked, after = current["arms"]
    require([before, after] == [prior["arms"][0], prior["arms"][2]]
            and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
            "unmarked serial controls changed")

    result = []
    for rank in (0, 1):
        for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl",
                     f"later-layer{attention_layer}-p13-rank{rank}.json"):
            path = Path("capture/mtp") / name
            require((root / path).read_bytes() == (verifier / path).read_bytes(),
                    "passive verifier trace changed")
        steps, old_steps = (load_steps(run, "control", rank) for run in (root, control))
        frames, old_frames = (read_frames(run, "control", rank) for run in (root, control))
        require(steps[:2] == old_steps[:2] and all(frames[i] == old_frames[i] for i in (0, 1)),
                "earlier serial traces changed")
        gdn = []
        for layer in layers:
            left, right = (rows(root, mode, rank, layer=layer) for mode in ("control", "mtp"))
            old = rows(verifier, "mtp", rank, layer=layer)[1]
            serial, packet = left[2], right[1]
            require(serial["positions"] == [13] and packet["positions"] == [12, 13, 14, 15]
                    and serial["states"]["shared_serial_verify_applied"], "serial GDN route missing")
            require(packet["rows"] == old["rows"]
                    and {key: value for key, value in packet["states"].items()
                         if key != "later_packet_exit"} == old["states"],
                    "passive verifier GDN trace changed")
            a, b = (selected_sites(frame, 13) for frame in (serial, packet))
            entry = serial["states"]["serial_verify"]
            final = serial["states"]["later_serial_exit"]
            exit_slots = packet["states"]["later_packet_exit"]["recurrent_slots"]
            require(len(exit_slots) == 4 and len(entry["recurrent_slots"]) == len(final["recurrent_slots"]) == 1,
                    "unexpected recurrence inventory")
            gdn.append({
                "layer": layer,
                "stages_exact": {key: a[key] == b[key] for key in STAGES},
                "convolution_operands_exact": a["convolution_operands"] == b["convolution_operands"],
                "convolution_history_carry_exact": final["conv_slot"] == selected_sites(packet, 14)["convolution_operands"][0],
                "recurrent_entry_exact": entry["recurrent_slots"][0] == exit_slots[0],
                "recurrent_exit_exact": final["recurrent_slots"][0] == exit_slots[1],
            })

        name = f"later-layer{attention_layer}-p14-rank{rank}.json"
        left, right = (read(root / "capture" / mode / name) for mode in ("control", "mtp"))
        require((left["rank"], left["position"], left["packet"]) == (rank, 14, [14])
                and (right["rank"], right["position"], right["packet"]) == (rank, 14, [12, 13, 14, 15]),
                "attention owner changed")
        a, b = (x["stages"] for x in (left, right))
        attention = {
            "qkv_exact": a["qkv"] == b["qkv"],
            "query_exact": a["core"]["inputs"][0] == b["core"]["inputs"][0],
            "logical_fp8_cache_exact": a["core"]["logical_cache"] == b["core"]["logical_cache"],
            "stock_attention_output_exact": a["core"]["output"] == b["core"]["output"],
            "verifier_paged_shadow_matches_serial": a["core"]["output"] == b["core"]["paged_shadow"],
        }
        decoder = compare(root, 11, rank)["rows"]
        cohort = "fourth" if fourth else "third"
        result.append({"rank": rank, f"position13_{cohort}_gdn": gdn,
                       "position14_attention": attention, "decoder": decoder[2:]})
    return {"run": root.name, "frozen_control": control.name, "frozen_verifier": verifier.name,
            "restored_stream": stream, "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fourth", action="store_true")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

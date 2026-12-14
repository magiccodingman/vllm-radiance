"""Grade a bounded two-rank sweep against exact attention and state receipts."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from assess_qwen38_native_verifier import load_steps
from stage_qwen38_gdn_attention_sweep import attention_layers_for, gdn_layers_for


def read(path):
    return json.loads(path.read_bytes())


def grade(root, frozen, *, frontier_end=31):
    gdn_layers = gdn_layers_for(frontier_end)
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    restored = read(root / "restored-stream.json")
    require(restored["done"] and restored["finish_events"] == 1 and restored["content_chunks"] > 0,
            "experimental endpoint did not restore")
    for mode in ("control", "mtp"):
        wire, prior = (read(path / f"{mode}.json") for path in (root, frozen))
        require(wire.keys() == prior.keys() and all(wire[key] == prior[key] for key in prior if key != "arms"),
                "wire metadata changed")
        before, marked, after = wire["arms"]
        require([before, after] == [prior["arms"][0], prior["arms"][2]] and marked["marked"]
                and marked["metrics"] == prior["arms"][1]["metrics"], "unmarked wires or scheduling changed")

    ranks = []
    for rank in (0, 1):
        for mode in ("control", "mtp"):
            steps, old_steps = (load_steps(path, mode, rank) for path in (root, frozen))
            frames, old_frames = (read_frames(path, mode, rank) for path in (root, frozen))
            require(steps[0] == old_steps[0] and frames[0] == old_frames[0]
                    and steps[1]["rows"][0] == old_steps[1]["rows"][0]
                    and normalized_frame(frames[1], 12) == normalized_frame(old_frames[1], 12),
                    "untouched prefix or historical focal row changed")
        decoder = compare(root, 11, rank)["rows"][2:]
        attention = []
        for pos in (13, 14):
            admitted = True
            for layer in attention_layers_for(frontier_end):
                name = f"sweep-layer{layer}-p{pos}-rank{rank}.json"
                left, right = (read(root / "capture" / mode / name) for mode in ("control", "mtp"))
                require((left["rank"], left["position"], left["packet"],
                         right["rank"], right["position"], right["packet"])
                        == (rank, pos, [pos], rank, pos, [12, 13, 14, 15]),
                        "sweep attention ownership changed")
                a, b = (record["stages"] for record in (left, right))
                core = b["core"]
                applied = core["applied"]
                checks = {
                    "serial_qkv_exact": a["qkv"] == b["qkv"],
                    "serial_query_exact": a["core"]["inputs"][0] == core["inputs"][0],
                    "serial_cache_exact": a["core"]["logical_cache"] == core["logical_cache"],
                    "serial_paged_exact": a["core"]["output"] == core["paged_shadow"],
                }
                require(core["candidate_checks"] == checks and (not applied or admitted and all(checks.values())),
                        "sweep admission failed its local evidence")
                admitted = applied
                attention.append({"position": pos, "layer": layer, "applied": applied, **checks,
                                  "output_projection_exact": a["output"]["output"] == b["output"]["output"]})

        gdn = []
        for item in decoder:
            pos, first = item["context_position"], item["first_unequal_layer"]
            for layer in gdn_layers:
                if first is not None and layer > first:
                    break
                left, right = (rows(root, mode, rank, layer=layer) for mode in ("control", "mtp"))
                (serial,) = (frame for frame in left.values() if frame["positions"] == [pos])
                packet = right[1]
                require(packet["positions"] == [12, 13, 14, 15]
                        and serial["states"]["shared_serial_verify_applied"], "missing serial GDN discharge")
                a, b = (selected_sites(frame, pos) for frame in (serial, packet))
                entry = serial["states"]["serial_verify"]
                after = serial["states"]["later_serial_exit"]
                slots = packet["states"]["later_packet_exit"]["recurrent_slots"]
                require(len(slots) == 4 and len(entry["recurrent_slots"]) == len(after["recurrent_slots"]) == 1,
                        "unexpected recurrent state ownership")
                gdn.append({"position": pos, "layer": layer,
                            "first_unequal_stage": next((key for key in STAGES if a[key] != b[key]), None),
                            "convolution_history_carry_exact": after["conv_slot"] == selected_sites(packet, pos + 1)["convolution_operands"][0],
                            "recurrent_entry_exact": entry["recurrent_slots"][0] == slots[pos - 13],
                            "recurrent_exit_exact": after["recurrent_slots"][0] == slots[pos - 12]})
        ranks.append({"rank": rank, "decoder": decoder, "attention": attention, "gdn_until_first_difference": gdn})
    require([(row["position"], row["layer"], row["applied"]) for row in ranks[0]["attention"]]
            == [(row["position"], row["layer"], row["applied"]) for row in ranks[1]["attention"]],
            "TP ranks disagreed on sweep admission")
    return {"run": root.name, "reference": frozen.name, "restored_stream": restored, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    frontier = parser.add_mutually_exclusive_group()
    frontier.add_argument("--include-frontier", dest="frontier_end", action="store_const", const=32)
    frontier.add_argument("--frontier-end", type=int, choices=(31, 32, 34, 63))
    parser.set_defaults(frontier_end=31)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

"""Grade the native serial GDN cohort on consecutive accepted rows."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from stage_qwen38_later_serial import COHORTS

MODES = ("control", "mtp")


def read(path):
    return json.loads(path.read_bytes())


def grade(root, frozen, layers=(0,), *, serial_reference=None):
    require(layers in COHORTS, "unknown later serial cohort")
    serial_reference = frozen if serial_reference is None else serial_reference
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    for mode in MODES:
        reference = frozen if mode == "mtp" else serial_reference
        current, prior = (read(path / f"{mode}.json") for path in (root, reference))
        require(current.keys() == prior.keys()
                and all(current[key] == prior[key] for key in prior if key != "arms"),
                "wire metadata changed")
        before, marked, after = current["arms"]
        require([before, after] == [prior["arms"][0], prior["arms"][2]]
                and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
                "unmarked controls or accepted verifier counts changed")
        if mode == "mtp":
            require(current == prior, "passive verifier wire changed")

    result = []
    boundaries = []
    missing = set()
    for rank in (0, 1):
        current = compare(root, 11, rank)["rows"]
        prior = compare(frozen, 11, rank, serial_root=serial_reference)["rows"]
        require(current[:2] == prior[:2], "earlier serial intervention changed")
        for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl",
                     f"heldout-paged-family-rank{rank}.json"):
            relative = Path("capture/mtp") / name
            require((root / relative).read_bytes() == (frozen / relative).read_bytes(),
                    "passive verifier trace changed")
        control_frames = read_frames(root, "control", rank)
        verifier_frames = read_frames(root, "mtp", rank)
        for item in current[2:]:
            pos = item["context_position"]
            layer = item["first_unequal_layer"]
            exact = None
            if layer is not None:
                left = normalized_frame(control_frames[item["output_offset"]], pos)["layers"][layer]
                right = normalized_frame(verifier_frames[1], pos)["layers"][layer]
                exact = [a == b for a, b in zip(left, right, strict=True)]
            boundaries.append({**item, "rank": rank, "first_unequal_layer_outputs_exact": exact})
        for layer in layers:
            if layer == 6:
                relative = Path("capture/mtp") / f"gdn6-rank{rank}.jsonl"
                if not (root / relative).exists() and not (frozen / relative).exists():
                    control = rows(root, "control", rank, layer=layer)
                    require(all(control[offset]["states"]["shared_serial_verify_applied"]
                                for offset in (2, 3)), "serial layer-six route did not execute")
                    missing.add(layer)
                    continue
            serial, verifier = (rows(root, mode, rank, layer=layer) for mode in MODES)
            stock = rows(frozen, "mtp", rank, layer=layer)
            packet = verifier[1]
            after_packet = packet["states"]["later_packet_exit"]
            require(packet["positions"] == [12, 13, 14, 15] and after_packet["accepted"] == [1]
                    and len(after_packet["recurrent_slots"]) == 4,
                    "verifier recurrent write inventory changed")
            require(packet["rows"] == stock[1]["rows"]
                    and {key: value for key, value in packet["states"].items()
                         if key != "later_packet_exit"} == {
                            key: value for key, value in stock[1]["states"].items()
                            if key != "later_packet_exit"
                        },
                    f"passive layer-{layer} verifier trace changed")
            for item in current[2:]:
                pos = item["context_position"]
                (target,) = (frame for frame in serial.values() if frame["positions"] == [pos])
                require(target["states"]["shared_serial_verify_applied"],
                        "later single-row route did not execute")
                entry = target["states"]["serial_verify"]
                final = target["states"]["later_serial_exit"]
                left, right = (selected_sites(frame, pos) for frame in (target, packet))
                require(all(stage in left and stage in right for stage in STAGES),
                        "later convolution trace inventory changed")
                operands_exact = left["convolution_operands"] == right["convolution_operands"]
                require(layer != 0 or operands_exact, "layer-zero convolution operands changed")
                stages = {stage: left[stage] == right[stage] for stage in STAGES}
                index = packet["positions"].index(pos)
                require(entry["conv_columns"] == final["conv_columns"] == 3
                        and entry["accepted"] == final["accepted"] == [1]
                        and len(entry["recurrent_slots"]) == len(final["recurrent_slots"]) == 1,
                        "later native serial state layout changed")
                result.append({
                    **item, "rank": rank, "layer": layer, "stages_exact": stages,
                    "convolution_operands_exact": operands_exact,
                    "logical_history_published_exact": (
                        final["conv_slot"] == selected_sites(packet, pos + 1)["convolution_operands"][0]
                    ),
                    "recurrent_entry_exact": (
                        entry["recurrent_slots"][0] == after_packet["recurrent_slots"][index - 1]
                    ),
                    "recurrent_exit_exact": (
                        final["recurrent_slots"][0] == after_packet["recurrent_slots"][index]
                    ),
                })
    return {"run": root.name, "reference": frozen.name,
            "restored_stream": stream, "later_rows": result, "decoder_boundaries": boundaries,
            "missing_paired_gdn_layers": sorted(missing)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0])
    parser.add_argument("--serial-reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.root, args.frozen, tuple(args.layers), serial_reference=args.serial_reference), indent=2))

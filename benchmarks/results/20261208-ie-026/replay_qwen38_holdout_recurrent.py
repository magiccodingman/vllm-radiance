"""Replay the authenticated held-out packet and isolate its first recurrent update."""

import argparse
import json
from pathlib import Path

import torch

from assess_qwen38_holdout_recurrent import grade, load, require
from replay_qwen38_pos15_packet import replay_native_rows
from replay_qwen38_recurrent import digest, replay, stats


def run(root, serial, verifier, layer=0, *, frozen_serial=None, frozen_verifier=None):
    if layer in (4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17):
        from assess_qwen38_holdout_layer2_live import grade as grade_scoped

        if layer in (10, 12, 13, 14, 16, 17):
            require(frozen_verifier is not None, f"layer {layer} requires a frozen verifier")
        live = grade_scoped(root, verifier, layer=layer, verifier_ref=frozen_verifier)
        authenticated = {"ranks": [dict(rank=row["rank"], **row["recurrence_comparison"])
                                   for row in live["ranks"]]}
        serial_capture = (root, root)
        verifier_capture = (root if layer in (9, 10, 12, 13, 14, 16, 17) else verifier, frozen_verifier or verifier)
    elif layer == 2:
        from assess_qwen38_holdout_layer2_recurrent import grade as grade_layer_two

        require(frozen_serial is not None and frozen_verifier is not None,
                "layer two requires both frozen controls")
        authenticated = grade_layer_two(root, serial, frozen_verifier, frozen_serial)
        serial_capture, verifier_capture = (serial, serial), (root, frozen_verifier)
    else:
        if layer:
            from assess_qwen38_holdout_conv_live import grade as grade_live

            grade_live(root, verifier, layer=layer)
        authenticated = grade(root, serial, verifier, layer=layer)
        serial_capture, verifier_capture = (root, serial), (root, verifier)
    outcomes = []
    for row in authenticated["ranks"]:
        rank = row["rank"]
        torch.cuda.set_device(rank)
        require(torch.cuda.get_device_properties(rank).gcnArchName.split(":")[0] == "gfx1201",
                "native recurrence replay requires gfx1201")
        require(all(exact for name, exact in row["operands_exact"].items() if name != "entry_state"),
                "recurrent numerical replay requires matching convolution and gate operands")
        control = load(*serial_capture, "control", rank, layer=layer)
        mtp = load(*verifier_capture, "mtp", rank, layer=layer)
        packet = {"values": mtp, "gated": False}
        grouped, group_pool = replay_native_rows(packet, 0, 4, mtp["entry_state"])
        require(digest(grouped) == digest(mtp["native_output"])
                and digest(group_pool[1]) == digest(mtp["next_state"]),
                "four-row native packet or focal next state did not reproduce")
        focal, focal_pool = replay_native_rows(packet, 0, 1, mtp["entry_state"])
        require(digest(focal[0]) == digest(grouped[0]) and digest(focal_pool[1]) == digest(group_pool[1]),
                "isolating the first verifier row changed its recurrence")
        reentry, reentry_pool = replay_native_rows(packet, 0, 1, control["entry_state"])
        serial_result = replay(control, digest(grouped[0]))
        outcomes.append({
            "rank": rank,
            "native_grouped_exact": True,
            "first_grouped_row_isolation_exact": True,
            "effective_entry_exact": row["operands_exact"]["entry_state"],
            "grouped_with_serial_entry": {"output": stats(reentry[0], grouped[0]),
                                          "next_state": stats(reentry_pool[1], group_pool[1])},
            "serial_and_r4d": serial_result,
        })
    return {"capture": root.name, **({"layer": layer} if layer else {}), "ranks": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17), default=0)
    parser.add_argument("--frozen-serial", type=Path)
    parser.add_argument("--frozen-verifier", type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))

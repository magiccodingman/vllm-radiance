"""Compare serial and accepted MTP decoder rows on the first held-out packet."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_native_verifier import load_steps
from qwen38_mtp_wire_capture import STATS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(root, initial, rank, *, serial_root=None):
    serial_root = root if serial_root is None else serial_root
    serial = load_steps(serial_root, "control", rank)
    grouped = load_steps(root, "mtp", rank)
    require([len(s["rows"]) for s in serial] == [1, 1, 1, 1]
            and [len(s["rows"]) for s in grouped[:2]] == [1, 4],
            "unexpected serial or verifier packet geometry")
    require(grouped[1]["scheduled"] == 4, "missing native width-three verifier packet")
    require(all(row["position"] > initial + 4 for step in grouped[2:] for row in step["rows"]),
            "later probe packet overlapped the first verifier packet")
    target = [(s["step"], s["rows"][0]) for s in serial]
    verifier = [(s["step"], row) for s in grouped for row in s["rows"]][:4]
    frames = [read_frames(serial_root, "control", rank), read_frames(root, "mtp", rank)]
    result = []
    for offset, ((left_step, left), (right_step, right)) in enumerate(zip(target, verifier, strict=True)):
        position = initial + offset
        require(left["position"] == right["position"] == position and left["token"] == right["token"],
                "trace no longer follows identical accepted token history")
        a, b = (normalized_frame(frame[step], position)
                for frame, step in zip(frames, (left_step, right_step), strict=True))
        require(list(a["layers"]) == list(b["layers"]) == list(range(64)),
                "decoder layer inventory changed")
        differences = [layer for layer in a["layers"] if a["layers"][layer] != b["layers"][layer]]
        result.append({"output_offset": offset, "context_position": position,
                       "same_exposed_embedding": a["embedding"] == b["embedding"]
                       if a["embedding"] is not None and b["embedding"] is not None else None,
                       "first_unequal_layer": differences[0] if differences else None,
                       "unequal_layer_count": len(differences),
                       "hidden_exact": left["hidden_sha256"] == right["hidden_sha256"],
                       "logits_exact": left["logits_sha256"] == right["logits_sha256"]})
    return {"rank": rank, "later_grouped_steps_outside_output_window": len(grouped) - 2,
            "rows": result}


def grade(root, intervention_reference=None):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded run did not exit cleanly")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental streaming endpoint did not restore")
    serial, mtp = (json.loads((root / f"{mode}.json").read_bytes()) for mode in ("control", "mtp"))
    if intervention_reference is not None:
        for mode in ("control", "mtp"):
            name = f"{mode}.json"
            require((root / name).read_bytes() == (intervention_reference / name).read_bytes(),
                    "intervened wire changed from the authenticated run")
    for arm, mode, expected in ((serial, "control", [0, 0, 0]), (mtp, "mtp", [1, 3, 3])):
        require(arm["mode"] == mode and (arm["frozen_wire"] or intervention_reference is not None)
                and [row["marked"] for row in arm["arms"]] == [False, True, False]
                and all([row["metrics"][key] for key in STATS] == expected for row in arm["arms"]),
                "wire or accepted packet gate failed")
    require(all(serial[k] == mtp[k] for k in ("fixture", "prefix_tokens", "prefix_digest", "initial_position")),
            "replayed prefix changed between arms")
    return {"run": root.name, "wire_controls": [serial, mtp], "restored_stream": stream,
            "ranks": [compare(root, serial["initial_position"], rank) for rank in (0, 1)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--intervention-reference", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

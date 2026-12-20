"""Grade the shared serial candidate against authenticated 16–18 witnesses."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, selected_sites
from assess_qwen38_native_verifier import load_steps

LAYERS = (16, 17, 18)
POSITION = 12


def grade(root, prior, verifier, *, layers=LAYERS, frozen_verifier=None):
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists()
            and stream["done"] and stream["content_chunks"] > 0 and stream["finish_events"] == 1,
            "guarded run or endpoint restoration failed")
    wire, frozen_wire = (json.loads((run / "control.json").read_bytes()) for run in (root, prior))
    keys = ("mode", "fixture", "prefix_tokens", "prefix_digest", "initial_position")
    require(all(wire[k] == frozen_wire[k] for k in keys)
            and [arm["marked"] for arm in wire["arms"]] == [False, True, False]
            and all(not any(arm["metrics"].values()) for arm in wire["arms"])
            and all(wire["arms"][i]["matches_stock_wire"] for i in (0, 2))
            and wire["initial_position"] == POSITION - 1, "stock wire controls changed")
    if frozen_verifier is not None:
        require((root / "mtp.json").read_bytes() == (frozen_verifier / "mtp.json").read_bytes(),
                "verifier wire changed")
    reports = []
    for rank in (0, 1):
        if frozen_verifier is not None:
            for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl"):
                require((root / "capture" / "mtp" / name).read_bytes()
                        == (frozen_verifier / "capture" / "mtp" / name).read_bytes(),
                        "frozen verifier trace changed")
        lanes = ((root, "control"), (prior, "control"), (verifier, "mtp"))
        frames = [read_frames(run, mode, rank) for run, mode in lanes]
        steps = [load_steps(run, mode, rank) for run, mode in lanes]
        require(steps[0][0] == steps[1][0]
                and normalized_frame(frames[0][0], POSITION - 1) ==
                normalized_frame(frames[1][0], POSITION - 1), "preceding trace changed")
        focal = [arm[1]["rows"][0] for arm in steps]
        require(all(row["position"] == POSITION and row["token"] == focal[0]["token"] for row in focal),
                "focal history changed")
        current, target = (normalized_frame(frames[i][1], POSITION)["layers"] for i in (0, 2))
        require(list(current) == list(target) == list(range(64)), "decoder inventory changed")
        sites = []
        for layer in layers:
            control, reference = (rows(run, mode, rank, layer=layer)[1]
                                  for run, mode in (lanes[0], lanes[2]))
            applied = control["states"].get("shared_serial_verify_applied") is True
            left, right = (selected_sites(frame, POSITION) for frame in (control, reference))
            sites.append(dict(layer=layer, dispatched=applied,
                              stages_exact={key: left.get(key) == right[key] for key in STAGES},
                              decoder_exact=current[layer] == target[layer]))
        reports.append(dict(rank=rank, sites=sites,
                            first_unequal_decoder_layer=next((i for i in current if current[i] != target[i]), None),
                            logits_exact=focal[0]["logits_sha256"] == focal[2]["logits_sha256"]))
    return dict(run=root.name, previous=prior.name, verifier=verifier.name, restored_stream=stream,
                wire=wire, ranks=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    parser.add_argument("--frozen-verifier", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

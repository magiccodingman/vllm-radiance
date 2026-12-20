"""Grade the canonical normalization intervention against the frozen verifier."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_native_verifier import load_steps
from stage_qwen38_later_norm_apply import contract


def read(path):
    return json.loads(path.read_bytes())


def grade(root, frozen, reference):
    expected = contract(read(reference))
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint did not restore")
    current, prior = (read(path / "control.json") for path in (root, frozen))
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "serial wire identity changed")
    before, marked, after = current["arms"]
    require([before, after] == [prior["arms"][0], prior["arms"][2]]
            and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
            "unmarked controls or scheduler counters changed")
    outcomes = []
    for rank in (0, 1):
        raw, old = (load_steps(path, "control", rank) for path in (root, frozen))
        frames, old_frames = (read_frames(path, "control", rank) for path in (root, frozen))
        require(raw[:3] == old[:3] and all(frames[i] == old_frames[i] for i in range(3)),
                "earlier serial rows changed")
        name = f"later-layer5-p14-rank{rank}.json"
        observed = read(root / "capture/control" / name)
        verifier = read(frozen / "capture/mtp" / name)
        require((observed["rank"], observed["position"], observed["packet"]) == (rank, 14, [14])
                and (verifier["rank"], verifier["position"], verifier["packet"])
                == (rank, 14, [12, 13, 14, 15]), "incorrect layer-five row")
        a, b = (row["stages"] for row in (observed, verifier))
        canonical = [[expected[rank]["canonical_hidden_sha256"]],
                     [expected[rank]["canonical_residual_sha256"]]]
        require(a["norm"]["output"] == b["norm"]["output"] == canonical,
                "live normalization did not emit the canonical hidden and residual")
        output_parity = {key: a[key]["output"] == b[key]["output"] for key in a}
        candidate = compare(frozen, 11, rank, serial_root=root)["rows"]
        baseline = compare(frozen, 11, rank)["rows"]
        require(candidate[:3] == baseline[:3], "earlier decoder comparison changed")
        c = normalized_frame(frames[3], 14)["layers"]
        d = normalized_frame(read_frames(frozen, "mtp", rank)[1], 14)["layers"]
        outcomes.append({"rank": rank, "position": 14, "norm_output_exact": True,
                         "output_parity": output_parity, "layer_five_decoder_exact": c[5] == d[5],
                         "prior_first_unequal_layer": baseline[3]["first_unequal_layer"],
                         "decoder": candidate[3]})
    return {"run": root.name, "frozen_verifier": frozen.name, "restored_stream": stream,
            "rows": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "reference"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

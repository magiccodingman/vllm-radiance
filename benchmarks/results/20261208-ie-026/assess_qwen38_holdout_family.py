"""Compare the held-out GDN family after the verified layer-zero joint repair."""

import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, selected_sites
from stage_qwen38_holdout_family import LAYERS


def frame(folder, rank, layer, mode):
    path = folder / f"gdn{layer}-rank{rank}.jsonl"
    (observation,) = (json.loads(line) for line in path.read_text().splitlines())
    positions = [12] if mode == "control" else [12, 13, 14, 15]
    require((observation["rank"], observation["step"], observation["positions"]) == (rank, 1, positions),
            "wrong observer rank or packet")
    return observation


def compare(serial, grouped):
    left, right = (selected_sites(arm, 12) for arm in (serial, grouped))
    required = set(STAGES) | {"convolution_operands"}
    require(required.issubset(left) and required.issubset(right), "missing measured GDN stage")
    exact = {stage: left[stage] == right[stage] for stage in STAGES}
    s = serial["states"]["native_serial"]
    m = grouped["states"]["r4d_verifier"]
    require(len(s["recurrent_slots"]) == 1 and len(m["recurrent_slots"]) == 4 and m["accepted"] == [1],
            "effective recurrence entry is not the first verifier column")
    return {"stages_exact": exact,
            "first_unequal_observed_stage": next((stage for stage in STAGES if not exact[stage]), None),
            "convolution_operands_exact": dict(zip(
                ("history", "weight", "bias"),
                (a == b for a, b in zip(left["convolution_operands"], right["convolution_operands"], strict=True)),
                strict=True)),
            "effective_recurrence_entry_exact": s["recurrent_slots"][0] == m["recurrent_slots"][0]}


def grade(root, serial, verifier):
    require((root / "exit-status.txt").read_text().strip() == "0" and not (root / "watchdog-stop").exists(),
            "guarded observer run failed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    folders = []
    for mode, old in (("control", serial), ("mtp", verifier)):
        wire = f"{mode}.json"
        require((root / wire).read_bytes() == (old / wire).read_bytes(), f"{mode} wire changed")
        folder, frozen = (path / "capture" / mode for path in (root, old))
        folders.append(folder)
        for rank in (0, 1):
            for prefix in ("rank", "layers-rank", "gdn0-rank"):
                filename = f"{prefix}{rank}.jsonl"
                require((folder / filename).read_bytes() == (frozen / filename).read_bytes(),
                        f"{mode} frozen rank trace changed: {filename}")
    return {"run": root.name, "serial_reference": serial.name, "verifier_reference": verifier.name,
            "restored_stream": stream, "ranks": {
                rank: {layer: compare(*(frame(folder, rank, layer, mode) for folder, mode in
                                        zip(folders, ("control", "mtp"), strict=True))) for layer in LAYERS}
                for rank in (0, 1)
            }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

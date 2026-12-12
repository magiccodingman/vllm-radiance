"""Locate the earliest measured layer-zero GDN difference on a held-out history."""

import argparse
import json
from pathlib import Path

from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_decoder import grade as grade_decoder, require
from assess_qwen38_native_verifier import load_steps

STAGES = ("input", "qkvz", "ba", "convolution_split", "core", "z", "norm", "output")


def selected_sites(frame, position):
    index = frame["positions"].index(position)
    return {name: [plane[index] if plane is not None else None for plane in planes]
            for name, planes in frame["rows"].items()}


def grade(root, decoder_root):
    decoder = grade_decoder(root)
    frozen = grade_decoder(decoder_root)
    require(decoder["wire_controls"] == frozen["wire_controls"] and decoder["ranks"] == frozen["ranks"],
            "GDN observer changed the captured layer-level result")
    result = {}
    for rank in (0, 1):
        native = [load_steps(root, mode, rank) for mode in ("control", "mtp")]
        for mode, steps in zip(("control", "mtp"), native, strict=True):
            require(steps == load_steps(decoder_root, mode, rank),
                    "GDN observer changed raw verifier tensors")
        serial, mtp = (rows(root, mode, rank) for mode in ("control", "mtp"))
        rank_rows = []
        for position in decoder["ranks"][rank]["rows"]:
            index = position["output_offset"]
            logical = position["context_position"]
            a, b = serial[index], mtp[0 if index == 0 else 1]
            left, right = (selected_sites(frame, logical) for frame in (a, b))
            common = [site for site in STAGES if site in left and site in right]
            require({"input", "qkvz", "ba", "core", "z", "norm", "output"}.issubset(common),
                    "incomplete layer-zero GDN observation")
            exact = {site: left[site] == right[site] for site in common}
            rank_rows.append({"position": logical, "stages_exact": exact,
                              "missing_common_stages": [site for site in STAGES if site not in common],
                              "first_unequal_observed_stage": next((s for s in common if not exact[s]), None),
                              "state_sites": {"serial": list(a["states"]), "mtp": list(b["states"])}})
        result[rank] = rank_rows
    return {"run": root.name, "reference_run": decoder_root.name,
            "restored_stream": decoder["restored_stream"], "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("decoder_root", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

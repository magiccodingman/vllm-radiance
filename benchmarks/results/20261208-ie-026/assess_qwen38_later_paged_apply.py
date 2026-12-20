"""Grade the live two-row paged intervention against its paired frozen trace."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_native_verifier import load_steps


def read(path):
    return json.loads(path.read_bytes())


def grade(root, frozen):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    current, prior = [read(run / "mtp.json") for run in (root, frozen)]
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "wire metadata changed")
    before, marked, after = current["arms"]
    require([before, after] == [prior["arms"][0], prior["arms"][2]]
            and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
            "unmarked controls or verifier counts changed")
    results = []
    for rank in (0, 1):
        summary = compare(root, 11, rank, serial_root=frozen)["rows"]
        prior_summary = compare(frozen, 11, rank)["rows"]
        live, old = [load_steps(run, "mtp", rank) for run in (root, frozen)]
        frames, old_frames = [read_frames(run, "mtp", rank) for run in (root, frozen)]
        require(live[0] == old[0] and frames[0] == old_frames[0]
                and live[1]["rows"][0] == old[1]["rows"][0]
                and normalized_frame(frames[1], 12) == normalized_frame(old_frames[1], 12)
                and summary[:2] == prior_summary[:2],
                "the untouched prefix or historical focal result changed")
        for item in summary[2:]:
            pos = item["context_position"]
            name = f"later-attention-p{pos}-rank{rank}.json"
            serial = read(frozen / "capture/control" / name)
            shadow = read(frozen / "capture/mtp" / name)
            candidate = read(root / "capture/mtp" / name)
            require((candidate["rank"], candidate["position"], candidate["packet"])
                    == (rank, pos, [12, 13, 14, 15]), "later row owner changed")
            stages = candidate["stages"]
            core = stages["core"]
            expected = serial["stages"]["core"]["output"]
            require(stages["qkv"] == shadow["stages"]["qkv"]
                    and {key: value for key, value in core.items() if key != "applied"}
                    == shadow["stages"]["core"]
                    and core["applied"] == {"output": expected, "focal_preserved": True,
                                            "fourth_row_preserved": True},
                    "later paged intervention changed its frozen inputs or unowned rows")
            previous = prior_summary[item["output_offset"]]
            results.append({
                **item, "rank": rank,
                "prior_first_unequal_layer": previous["first_unequal_layer"],
                "paged_attention_matches_serial": True,
                "untouched_fourth_attention_row_exact": True,
                "output_projection_input_exact": stages["output"]["inputs"] == serial["stages"]["output"]["inputs"],
                "output_projection_exact": stages["output"]["output"] == serial["stages"]["output"]["output"],
            })
    return {"run": root.name, "frozen_shadow": frozen.name, "restored_stream": stream,
            "later_rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

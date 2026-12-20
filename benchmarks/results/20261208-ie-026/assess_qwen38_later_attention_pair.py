"""Grade the live layer-seven replay and passive layer-eleven comparison."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import compare, require
from assess_qwen38_native_verifier import load_steps


def read(path):
    return json.loads(path.read_bytes())


def read_observation(root, mode, layer, position, rank):
    name = f"later-layer{layer}-p{position}-rank{rank}.json"
    result = read(root / "capture" / mode / name)
    packet = [position] if mode == "control" else [12, 13, 14, 15]
    require((result["rank"], result["position"], result["packet"]) == (rank, position, packet)
            and list(result["stages"]) == ["qkv", "core", "output"],
            "attention comparison has a different owner or incomplete trace")
    return result["stages"]


def grade(root, frozen, *, next_pair=False):
    applied, observed = (11, 15) if next_pair else (7, 11)
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = read(root / "restored-stream.json")
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    require((root / "control.json").read_bytes() == (frozen / "control.json").read_bytes(),
            "passive serial wire changed")
    current, prior = (read(path / "mtp.json") for path in (root, frozen))
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "verifier wire metadata changed")
    before, marked, after = current["arms"]
    require([before, after] == [prior["arms"][0], prior["arms"][2]]
            and marked["marked"] and marked["metrics"] == prior["arms"][1]["metrics"],
            "unmarked wires or accepted verifier counts changed")

    results = []
    for rank in (0, 1):
        for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl"):
            relative = Path("capture/control") / name
            require((root / relative).read_bytes() == (frozen / relative).read_bytes(),
                    "passive serial trace changed")
        live, old = (load_steps(path, "mtp", rank) for path in (root, frozen))
        frames, old_frames = (read_frames(path, "mtp", rank) for path in (root, frozen))
        require(live[0] == old[0] and frames[0] == old_frames[0]
                and live[1]["rows"][:2] == old[1]["rows"][:2]
                and all(normalized_frame(frames[1], pos) == normalized_frame(old_frames[1], pos)
                        for pos in (12, 13)), "earlier verifier rows changed")
        serial = read_observation(frozen, "control", applied, 14, rank)
        verifier = read_observation(root, "mtp", applied, 14, rank)
        shadow = read_observation(frozen, "mtp", applied, 14, rank)
        require(verifier["qkv"] == shadow["qkv"]
                and {key: value for key, value in verifier["core"].items() if key != "applied"}
                == shadow["core"]
                and verifier["core"]["applied"] == {"output": serial["core"]["output"],
                                                    "unowned_rows_exact": True},
                "later causal replay missed the authenticated row")
        next_serial = read_observation(root, "control", observed, 13, rank)
        next_mtp = read_observation(root, "mtp", observed, 13, rank)
        a, b = next_serial["core"], next_mtp["core"]
        results.append({
            "rank": rank,
            f"position14_layer{applied}": {
                "paged_output_exact": True,
                "unowned_attention_rows_exact": True,
                "output_projection_exact": verifier["output"]["output"] == serial["output"]["output"],
            },
            f"position13_layer{observed}": {
                "qkv_exact": next_serial["qkv"] == next_mtp["qkv"],
                "query_exact": a["inputs"][0] == b["inputs"][0],
                "logical_fp8_cache_exact": a["logical_cache"] == b["logical_cache"],
                "stock_output_exact": a["output"] == b["output"],
                "verifier_paged_shadow_matches_serial": a["output"] == b["paged_shadow"],
            },
            "decoder": compare(root, 11, rank)["rows"][2:],
        })
    return {"run": root.name, "reference": frozen.name, "restored_stream": stream, "ranks": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--next-pair", action="store_true")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

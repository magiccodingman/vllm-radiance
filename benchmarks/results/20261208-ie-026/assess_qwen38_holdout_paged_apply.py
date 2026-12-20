"""Verify the held-out paged intervention and localize any downstream difference."""

import argparse
import json
from pathlib import Path

from assess_qwen38_committed_attention import read_stage, require
from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_gdn0 import STAGES as GDN_STAGES, rows, selected_sites
from assess_qwen38_native_verifier import load_steps


def grade(root, serial, shadow, frozen, *, layer=3):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint restoration failed")
    current, prior = (json.loads((p / "mtp.json").read_text()) for p in (root, frozen))
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "wire metadata changed")
    left, right = current["arms"], prior["arms"]
    require([arm["marked"] for arm in left] == [False, True, False]
            and left[0] == right[0] and left[2] == right[2]
            and left[1]["metrics"] == right[1]["metrics"],
            "unmarked wires or verifier counters changed")

    outcomes = []
    for rank in (0, 1):
        target = read_stage(serial, "control", rank, start=12, layer=None if layer == 3 else layer)
        expected = read_stage(shadow, "mtp", rank, start=12, layer=None if layer == 3 else layer)
        live = read_stage(root, "mtp", rank, start=12, layer=None if layer == 3 else layer)
        if layer == 7:
            require(read_stage(root, "mtp", rank, start=12)
                    == read_stage(frozen, "mtp", rank, start=12), "prior layer-three paged receipt changed")
        if layer in (11, 15, 19, 23, 27, 31):
            prior_layers = (None, *(site for site in (7, 11, 15, 19, 23, 27) if site < layer))
            for prior_layer in prior_layers:
                require(read_stage(root, "mtp", rank, start=12, layer=prior_layer)
                        == read_stage(frozen, "mtp", rank, start=12, layer=prior_layer),
                        "prior paged receipt changed")
        core = live["core"]
        require({key: val for key, val in core.items() if key != "applied"} == expected["core"]
                and live["qkv"] == expected["qkv"]
                and core["applied"] == {"peers_exact": True, "focal": target["core"]["output"]},
                "paged candidate, peer rows or pre-intervention fingerprints changed")
        traces = [load_steps(p, m, rank) for p, m in ((serial, "control"), (frozen, "mtp"), (root, "mtp"))]
        frames = [read_frames(p, m, rank) for p, m in ((serial, "control"), (frozen, "mtp"), (root, "mtp"))]
        require(traces[1][0] == traces[2][0] and frames[1][0] == frames[2][0],
                "preceding full raw or decoder trace changed")
        focal = [lane[1]["rows"][0] for lane in traces]
        require(all(row["position"] == 12 and row["token"] == focal[0]["token"] for row in focal),
                "focal row does not share committed history")
        a, b, c = (normalized_frame(lane[1], 12) for lane in frames)
        require(all(list(lane["layers"]) == list(range(64)) for lane in (a, b, c))
                and all(a["layers"][i] == b["layers"][i] == c["layers"][i] for i in range(layer)),
                "upstream decoder layers changed")
        gap = [i for i in range(64) if a["layers"][i] != c["layers"][i]]
        next_layer = {}
        if layer == 3:
            next_sites = [selected_sites(rows(p, mode, rank, layer=4)[1], 12)
                          for p, mode in ((serial, "control"), (root, "mtp"))]
            next_layer = {
                "layer_four_gdn_exact": {
                    stage: next_sites[0][stage] == next_sites[1][stage] for stage in GDN_STAGES
                },
                "layer_four_convolution_operands_exact":
                    next_sites[0]["convolution_operands"] == next_sites[1]["convolution_operands"],
            }
        outcomes.append({
            **next_layer,
            "rank": rank,
            "core_replacement_exact": True,
            "output_projection_exact": live["output"] == target["output"],
            "unchanged_peer_attention_rows": True,
            "first_unequal_layer": gap[0] if gap else None,
            "unequal_layer_count": len(gap),
            "hidden_exact": focal[0]["hidden_sha256"] == focal[2]["hidden_sha256"],
            "logits_exact": focal[0]["logits_sha256"] == focal[2]["logits_sha256"],
        })
    return {"run": root.name, "serial": serial.name, "shadow": shadow.name, "verifier": frozen.name,
            "position": 12, "layer": layer, "restored_stream": stream, "ranks": outcomes}


def grade_family(root, serial, frozen, layers):
    """Grade the position-12 focal replay against the frozen two-arm cohort."""
    require(tuple(sorted(set(layers))) == layers and layers
            and all(layer in range(35, 64, 4) for layer in layers),
            "invalid family layer inventory")
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded replay failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "endpoint restoration failed")
    current, prior = (json.loads((p / "mtp.json").read_text()) for p in (root, frozen))
    require(current.keys() == prior.keys()
            and all(current[key] == prior[key] for key in prior if key != "arms"),
            "wire metadata changed")
    left, right = current["arms"], prior["arms"]
    require([arm["marked"] for arm in left] == [False, True, False]
            and left[0] == right[0] and left[2] == right[2]
            and left[1]["metrics"] == right[1]["metrics"],
            "unmarked wires or verifier counters changed")
    results = []
    for rank in (0, 1):
        receipt = json.loads((root / "capture" / "mtp" /
                              f"heldout-paged-family-rank{rank}.json").read_text())
        require(receipt["rank"] == rank and receipt["position"] == 12
                and list(receipt["sites"]) == list(map(str, layers))
                and all(site["peer_rows_exact"] for site in receipt["sites"].values()),
                "held-out attention admission or peer rows changed")
        lanes = ((serial, "control"), (frozen, "mtp"), (root, "mtp"))
        frames = [read_frames(run, mode, rank) for run, mode in lanes]
        steps = [load_steps(run, mode, rank) for run, mode in lanes]
        require(frames[1][0] == frames[2][0] and steps[1][0] == steps[2][0],
                "preceding full raw or decoder trace changed")
        focal = [lane[1]["rows"][0] for lane in steps]
        require(all(row["position"] == 12 and row["token"] == focal[0]["token"] for row in focal),
                "focal history changed")
        reference, before, after = (normalized_frame(lane[1], 12)["layers"] for lane in frames)
        require(list(reference) == list(before) == list(after) == list(range(64))
                and all(reference[i] == before[i] == after[i] for i in range(layers[0])),
                "decoder inventory or preceding layers changed")
        results.append(dict(rank=rank, sites=receipt["sites"],
                            first_unequal_layer=next((i for i in reference if reference[i] != after[i]), None),
                            logits_exact=focal[0]["logits_sha256"] == focal[2]["logits_sha256"]))
    return dict(run=root.name, serial=serial.name, verifier=frozen.name, position=12,
                layers=layers, restored_stream=stream, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "shadow", "frozen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(3, 7, 11, 15, 19, 23, 27, 31), default=3)
    parser.add_argument("--family-layers", nargs="+", type=int)
    args = parser.parse_args()
    if args.family_layers:
        if args.shadow != args.frozen:
            parser.error("family replay uses the same frozen run for both references")
        result = grade_family(args.root, args.serial, args.frozen, tuple(args.family_layers))
    else:
        result = grade(args.root, args.serial, args.shadow, args.frozen, layer=args.layer)
    print(json.dumps(result, indent=2))

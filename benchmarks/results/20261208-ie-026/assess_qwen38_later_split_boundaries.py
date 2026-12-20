"""Grade the paired layer-five MLP and layer-seven attention observations."""

import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_later_serial import grade as grade_gdn, read

MODES = ("control", "mtp")
MLP_SITES = ("norm", "gate_up", "activation", "down", "mlp")


def read_pair(root, site, pos, rank):
    name = f"later-{site}-p{pos}-rank{rank}.json"
    serial, verifier = (read(root / "capture" / mode / name) for mode in MODES)
    require(all(row["rank"] == rank and row["position"] == pos for row in (serial, verifier))
            and serial["packet"] == [pos] and verifier["packet"] == [12, 13, 14, 15],
            f"incorrect {site} packet or row ownership")
    return serial["stages"], verifier["stages"]


def grade(root, frozen, verifier, serial):
    gdn = grade_gdn(root, verifier, (0, 1, 2, 4, 5, 6), serial_reference=serial)
    require(gdn["decoder_boundaries"] == read(frozen / "grade.json")["decoder_boundaries"],
            "observer changed the decoder boundary")
    checked = 0
    for mode in MODES:
        entries = sorted((frozen / "capture" / mode).glob("*rank*.jsonl"))
        require(len(entries) >= 4, "missing frozen traces")
        for source in [frozen / f"{mode}.json", *entries]:
            relative = source.relative_to(frozen)
            require(source.read_bytes() == (root / relative).read_bytes(),
                    f"passive observer changed {relative}")
            checked += 1
    mlp, attention = [], []
    for rank in (0, 1):
        a, b = read_pair(root, "layer5", 14, rank)
        require(tuple(a) == tuple(b) == MLP_SITES and len(a["norm"]["output"]) == 2
                and len(b["norm"]["output"]) == 2, "incomplete layer-five chain")
        outputs = {key: a[key]["output"] == b[key]["output"] for key in MLP_SITES}
        mlp.append({
            "rank": rank, "context_position": 14,
            "norm_arguments_after_forward_exact": a["norm"]["inputs"] == b["norm"]["inputs"],
            "norm_hidden_exact": a["norm"]["output"][0] == b["norm"]["output"][0],
            "norm_residual_exact": a["norm"]["output"][1] == b["norm"]["output"][1],
            "output_exact_by_stage": outputs,
            "first_unequal_output": next((site for site in MLP_SITES if not outputs[site]), None),
        })
        a, b = read_pair(root, "layer7", 13, rank)
        require(tuple(a) == tuple(b) == ("qkv", "core", "output"),
                "incomplete layer-seven attention taps")
        attention.append({
            "rank": rank, "context_position": 13,
            "qkv_projection_exact": a["qkv"] == b["qkv"],
            "query_exact": a["core"]["inputs"][0] == b["core"]["inputs"][0],
            "logical_fp8_cache_exact": a["core"]["logical_cache"] == b["core"]["logical_cache"],
            "stock_attention_output_exact": a["core"]["output"] == b["core"]["output"],
            "verifier_paged_shadow_matches_serial": a["core"]["output"] == b["core"]["paged_shadow"],
            "output_projection_exact": a["output"]["output"] == b["output"]["output"],
        })
    return {"run": root.name, "reference": frozen.name, "frozen_files_checked": checked,
            "restored_stream": gdn["restored_stream"], "layer5_position14": mlp,
            "layer7_position13": attention}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "verifier", "serial"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

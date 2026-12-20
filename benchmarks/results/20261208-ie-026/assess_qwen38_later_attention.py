"""Bind later layer-three attention differences to matching packet histories."""

import argparse
from pathlib import Path
import json

from assess_qwen38_later_serial import grade as grade_gdn, read, require


def grade(root, frozen, stock):
    gdn = grade_gdn(root, stock, (0, 1, 2))
    result = []
    for mode in ("control", "mtp"):
        manifest = sorted((frozen / "capture" / mode).glob("*rank*.jsonl"))
        require(len(manifest) >= 4, "missing frozen native or scheduler traces")
        for source in [frozen / f"{mode}.json", *manifest]:
            relative = source.relative_to(frozen)
            require(source.read_bytes() == (root / relative).read_bytes(),
                    f"attention observer changed frozen capture {relative}")
    for rank in (0, 1):
        for pos in (13, 14):
            (upstream,) = (row for row in gdn["later_rows"] if
                           (row["rank"], row["context_position"], row["layer"]) == (rank, pos, 2))
            require(upstream["first_unequal_layer"] == 3
                    and all(upstream["stages_exact"].values())
                    and upstream["recurrent_exit_exact"], "layer-three upstream route changed")
            name = f"later-attention-p{pos}-rank{rank}.json"
            left, right = (read(root / "capture" / mode / name) for mode in ("control", "mtp"))
            require(all(item["rank"] == rank and item["position"] == pos
                        for item in (left, right))
                    and left["packet"] == [pos] and right["packet"] == [12, 13, 14, 15],
                    "attention receipt is from a different row or packet")
            serial, mtp = left["stages"], right["stages"]
            require(list(serial) == list(mtp) == ["qkv", "core", "output"],
                    "incomplete attention observations")
            a, b = serial["core"], mtp["core"]
            result.append({
                "rank": rank, "context_position": pos,
                "qkv_input_exact": serial["qkv"]["inputs"] == mtp["qkv"]["inputs"],
                "qkv_projection_exact": serial["qkv"]["output"] == mtp["qkv"]["output"],
                "query_exact": a["inputs"][0] == b["inputs"][0],
                "logical_fp8_cache_exact": a["logical_cache"] == b["logical_cache"],
                "stock_attention_output_exact": a["output"] == b["output"],
                "verifier_paged_shadow_matches_serial": b["paged_shadow"] == a["output"],
                "output_projection_input_exact": serial["output"]["inputs"] == mtp["output"]["inputs"],
                "output_projection_exact": serial["output"]["output"] == mtp["output"]["output"],
                "full_logits_exact": upstream["logits_exact"],
            })
    return {"run": root.name, "frozen_cohort": frozen.name, "stock": stock.name,
            "restored_stream": gdn["restored_stream"], "later_attention": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "stock"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))

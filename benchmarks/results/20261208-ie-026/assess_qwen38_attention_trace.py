"""Compare matched Qwen3.8 layer-three attention observations without publishing tensors."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


FOCAL = 14
STAGES = ("qkv", "core", "output")


def focal_record(path, *, state=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    matches = [row for row in rows if FOCAL in row["positions"]
               and (state is None or state in row["states"])]
    if len(matches) != 1:
        raise ValueError(f"Expected one authenticated focal record in {path}")
    return matches[0]


def focal_value(value, index):
    if value is None:
        return None
    if all(isinstance(item, str) for item in value):
        return value[index]
    return [focal_value(item, index) for item in value]


def compare(root, frozen, *, require_cache=False, require_prefix_replay=False):
    require_cache = require_cache or require_prefix_replay
    arms = {arm: json.loads((root / f"{arm}.json").read_text()) for arm in ("control", "mtp")}
    if any(row["unmarked_stock_exact"] is not True for row in arms.values()):
        raise ValueError("Unmarked controls drifted")
    if arms["mtp"]["archive"]["mtp"]["wire_exact"] is not True:
        raise ValueError("Marked MTP reference drifted")
    if (arms["control"]["candidate_sha256"] != frozen["wire"]["candidate_sha256"]
            or any(row["fixture_digest"] != frozen["wire"]["fixture_digest"]
                   for row in arms.values())):
        raise ValueError("Frozen intervention wire or fixture changed")
    results = []
    for rank in (0, 1):
        observations = {}
        hashes = {}
        for arm in arms:
            capture = root / "capture" / arm
            layer_path = capture / f"layers-rank{rank}.jsonl"
            attention_path = capture / f"gdn0-rank{rank}.jsonl"
            layers = focal_record(layer_path)
            attention = focal_record(attention_path, state="layer3_attention")
            if (layers["step"] != attention["step"] or layers["positions"] != attention["positions"]
                    or layers["rank"] != rank or attention["rank"] != rank):
                raise ValueError("Attention and decoder witnesses do not bind the same execution")
            index = layers["positions"].index(FOCAL)
            prefix = [focal_value(layers["layers"][str(i)], index) for i in range(4)]
            stages = attention["states"]["layer3_attention"]
            if set(stages) != set(STAGES) or any(set(row) != {"inputs", "output"} for row in stages.values()):
                raise ValueError("Attention trace contains incomplete boundary evidence")
            cache_rows = attention["states"].get("layer3_logical_kv")
            if require_cache and (cache_rows is None or cache_rows["length"] != FOCAL + 1
                    or len(cache_rows["scales"]) != 2
                    or any(len(cache_rows[part]) != FOCAL + 1 for part in ("keys", "values"))):
                raise ValueError("Logical K/V history is missing or incomplete")
            replay = attention["states"].get("layer3_prefix_replay")
            observations[arm] = prefix, stages, cache_rows, replay
            hashes[arm] = {path.name: sha256(path.read_bytes()).hexdigest()
                           for path in (layer_path, attention_path)}
        control, mtp = observations.values()
        prefix_exact = [a == b for a, b in zip(control[0], mtp[0], strict=True)]
        if prefix_exact != [True, True, True, False]:
            raise ValueError("The archived first unequal decoder boundary changed")
        comparisons = {site: {key: control[1][site][key] == mtp[1][site][key]
                              for key in ("inputs", "output")} for site in STAGES}
        result = dict(rank=rank, layer_outputs_exact=prefix_exact, attention=comparisons,
                      capture_sha256=hashes)
        if require_cache:
            a, b = control[2], mtp[2]
            result["cache"] = {
                "block_size": [a["block_size"], b["block_size"]],
                "scales_exact": a["scales"] == b["scales"],
                "unequal_keys": [index for index, pair in enumerate(zip(a["keys"], b["keys"], strict=True))
                                 if pair[0] != pair[1]],
                "unequal_values": [index for index, pair in enumerate(zip(a["values"], b["values"], strict=True))
                                   if pair[0] != pair[1]],
            }
        if require_prefix_replay:
            cache_evidence = result["cache"]
            if (not cache_evidence["scales_exact"] or cache_evidence["unequal_keys"]
                    or cache_evidence["unequal_values"]):
                raise ValueError("Prefix shadow replay requires identical captured cache history")
            if not comparisons["core"]["inputs"] or comparisons["core"]["output"]:
                raise ValueError("Prefix shadow replay requires the original attention-core divergence")
            replay = mtp[3]
            if (replay is None or replay["explicit_stock_exact"] is not True
                    or [replay["stock"]] != mtp[1]["core"]["output"]
                    or not 0 <= replay["focal_query_row"] < 4
                    or type(replay["changed_words"]) is not int or replay["changed_words"] < 0):
                raise ValueError("Prefix shadow replay did not bind the stock MTP output")
            result["prefix_replay"] = {
                "changed_words": replay["changed_words"],
                "cache_backed_matches_target_only": [replay["cache_backed"]] == control[1]["core"]["output"],
                "cache_backed_matches_stock_mtp": replay["cache_backed"] == replay["stock"],
            }
            if "paged" in replay:
                errors = replay["fp64_relative_l2"]
                if (set(errors) != {"stock_mtp", "cache_backed_prefix", "paged"}
                        or any(not math.isfinite(value) or value < 0 for value in errors.values())):
                    raise ValueError("Invalid FP64 attention reference error receipt")
                result["prefix_replay"]["paged_matches_target_only"] = (
                    [replay["paged"]] == control[1]["core"]["output"])
                result["prefix_replay"]["fp64_relative_l2"] = errors
        results.append(result)
    return dict(run=root.name, fixture_digest=arms["control"]["fixture_digest"],
                image=(root / "target" / "image-id.txt").read_text().strip(),
                wires=arms, results=results, kv_history_verified=require_cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--require-prefix-replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.root, json.loads(args.frozen.read_text()),
                             require_cache=args.require_cache,
                             require_prefix_replay=args.require_prefix_replay), indent=2))

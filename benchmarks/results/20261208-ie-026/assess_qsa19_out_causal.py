"""Certify the Block 19 rank-zero output projection on the position-56 pair."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from assess_verifier_emissions import assess as emissions, read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha


def assess(solo, mixed, frozen_solo, frozen_mixed, checkpoint):
    key = "model.language_model.layers.19.self_attn.o_proj.weight"
    index = read(checkpoint / "model.safetensors.index.json")["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as shard:
        source = shard.get_tensor(key)
    if source.shape != (2048, 4096) or source.dtype != torch.bfloat16:
        raise ValueError("unexpected QSA output checkpoint descriptor")
    weight = source[:, :2048].contiguous()
    results = {}
    exits = {}
    for arm, current, old in (("solo", solo, frozen_solo), ("mixed", mixed, frozen_mixed)):
        current, old = current / "panel-3", old / "panel-3"
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                name = wave + suffix
                if (current / name).read_bytes() != (old / name).read_bytes():
                    raise ValueError(f"observer-off control changed for {arm}")
        obs, baseline = current / "observer", old / "observer"
        for receipt in baseline.glob("next-wire-*-causal*-rank-*.json"):
            if (obs / receipt.name).read_bytes() != receipt.read_bytes():
                raise ValueError(f"previous replay changed for {arm}: {receipt.name}")
        for rank in (0, 1):
            name = f"next-wire-qsa19-rank-{rank}.json"
            left, right = read(obs / name), read(baseline / name)
            if ({k: v for k, v in left["stages"].items() if k != "projection-output"}
                    != {k: v for k, v in right["stages"].items() if k != "projection-output"}):
                raise ValueError(f"Block 19 pre-reduction evidence changed for {arm} rank {rank}")
        stem = "next-wire-gdn19-causal-out-rank-0"
        guard, receipt = read(obs / f"{stem}.config"), read(obs / f"{stem}.json")
        frame = torch.load(BytesIO(private_bytes(obs / f"{stem}.pt", 64 * 1024)),
                           weights_only=True, map_location="cpu")
        if (set(frame) != {"inputs", "stock", "exact"} or
                any(x.shape != (1, 2048) or x.dtype != torch.bfloat16 for x in frame.values())):
            raise ValueError("bad Block 19 projection capture")
        if (receipt["rank"] != 0 or receipt["position"] != 56 or receipt["section"] != "out"
                or receipt["step"] != guard["step"] or receipt["slot"] != guard["slot"]
                or not receipt["preserved_other_rows_and_section"]
                or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2
                or sha(weight) != guard["weight_sha256"]
                or receipt["weight_sha256"] != guard["weight_sha256"]
                or sha(frame["inputs"]) != guard["input_sha256"]
                or sha(frame["stock"]) != guard["stock_sha256"]):
            raise ValueError("Block 19 output replay did not authenticate")
        reference, _ = certify_tiled_fp64_bf16_projection(frame["inputs"], weight)
        if differing(reference, frame["exact"]) or sha(reference) != receipt["effective_sha256"]:
            raise ValueError("Block 19 output replay differs from independent reference")
        live = emissions(current, prefix_arm=arm, successor=True, next_wire=True)["frames"]
        stock = emissions(old, prefix_arm=arm, successor=True, next_wire=True)["frames"]
        if [f for f in live if f["query_positions"][0] != 56] != [
            f for f in stock if f["query_positions"][0] != 56
        ]:
            raise ValueError("predecessor verifier evidence changed")
        focal = [f for f in live if f["query_positions"][0] == 56]
        if len(focal) != 2 or focal[0]["score_hashes"] != focal[1]["score_hashes"]:
            raise ValueError("missing or divergent rank logits on the focal query")
        wave = "solo_before" if arm == "solo" else "paired_first"
        wire, old_wire = (read(panel / "on-positions.json")[wave] for panel in (current, old))
        if ([row for row in wire["transaction-retry"] if row["query_position"] < 56]
                != [row for row in old_wire["transaction-retry"] if row["query_position"] < 56]
                or wire["csharp-first-duplicate"] != old_wire["csharp-first-duplicate"]):
            raise ValueError("wire prefix or independent C# peer changed")
        exits[arm] = [read(obs / f"next-wire-decoder-rank-{r}.json")["layers"] for r in (0, 1)]
        results[arm] = dict(input_sha256=sha(frame["inputs"]), effective_sha256=sha(reference),
                            stock_differences=differing(frame["stock"], reference),
                            output_sha256=[read(obs / f"next-wire-qsa19-rank-{r}.json")["stages"]["projection-output"]
                                           for r in (0, 1)], first_query_hashes=focal[0]["first_query_hashes"],
                            focal_wire=next(row for row in wire["transaction-retry"] if row["query_position"] == 56))
    if results["solo"]["input_sha256"] != results["mixed"]["input_sha256"]:
        raise ValueError("Block 19 replay inputs differ")
    return dict(arms=results, first_unequal_exit={
        rank: next((layer for layer in range(40)
                    if exits["solo"][rank][str(layer)] != exits["mixed"][rank][str(layer)]), None)
        for rank in (0, 1)
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gdn25-output-baseline", type=Path)
    args = vars(parser.parse_args())
    baseline = args.pop("gdn25_output_baseline")
    torch.set_num_threads(2)
    report = assess(**args)
    if baseline is not None:
        from assess_next_wire_gdn2_causal import assess_gdn18_output

        report = assess_gdn18_output(
            args["solo"] / "panel-3", args["mixed"] / "panel-3", args["checkpoint"],
            report, read(baseline), block=25,
        )
    print(json.dumps(report, indent=2))

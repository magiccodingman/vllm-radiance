"""Verify the single-row position-56 Block 2 projection intervention."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_gdn29_packed_reference import PARTS
from assess_verifier_emissions import read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def assess(solo, mixed, frozen_solo, frozen_mixed, checkpoint, frozen_receipt):
    panels = (solo, mixed)
    frozen = (frozen_solo, frozen_mixed)
    weight = checkpoint_weight(checkpoint, 0, layer=2)
    captured = []
    for panel, original in zip(panels, frozen, strict=True):
        for name in ("off-before.json", "off-before-positions.json", "off-after.json", "off-after-positions.json"):
            if (panel / name).read_bytes() != (original / name).read_bytes():
                raise ValueError(f"causal replay changed the observer-off control in {panel}")
        obs = panel / "observer"
        guard = read(obs / "next-wire-gdn2-causal.json")
        old_state = read(original / "observer/next-wire-gdn2-rank-0.json")
        receipt = read(obs / "next-wire-gdn2-causal-rank-0.json")
        frame = torch.load(BytesIO(private_bytes(obs / "next-wire-gdn2-causal-rank-0.pt", 64 * 1024)),
                           map_location="cpu", weights_only=True)
        for name, shape in (("inputs", (1, 2048)), ("stock", (1, 6144)), ("exact", (1, 6144))):
            value = frame[name]
            if value.shape != shape or value.dtype != torch.bfloat16:
                raise ValueError("unexpected captured QKVZ descriptor")
        if (receipt["position"] != 56 or receipt["rank"] != 0 or receipt["step"] != guard["step"]
                or receipt["slot"] != guard["slot"] or not receipt["preserved_other_rows_and_z"]
                or not 0 < receipt["workspace_bytes"] <= 64 * 1024**2
                or sha(frame["inputs"]) != guard["input_sha256"] or sha(weight) != guard["weight_sha256"]
                or sha(frame["stock"]) != old_state["stages"]["projection"]["qkvz"]
                or receipt["weight_sha256"] != guard["weight_sha256"]):
            raise ValueError("QKVZ witness, checkpoint, or preservation failure")
        captured.append((frame, receipt))
    if differing(captured[0][0]["inputs"], captured[1][0]["inputs"]):
        raise ValueError("paired projection inputs do not match")
    reference, accounting = certify_tiled_fp64_bf16_projection(captured[0][0]["inputs"], weight)
    comparisons = []
    for frame, receipt in captured:
        if differing(reference, frame["exact"]):
            raise ValueError("live projection did not match the independent CPU arithmetic")
        corrected = frame["stock"].clone()
        corrected[:, PARTS["qkv"]] = reference[:, PARTS["qkv"]]
        if sha(corrected) != receipt["effective_sha256"]:
            raise ValueError("effective packed result differs from certified QKV plus stock Z")
        comparisons.append({part: differing(frame["stock"][:, section], reference[:, section])
                            for part, section in PARTS.items()})
    states = []
    for rank in (0, 1):
        pair = [read(panel / "observer" / f"next-wire-gdn2-rank-{rank}.json") for panel in panels]
        old = [read(panel / "observer" / f"next-wire-gdn2-rank-{rank}.json") for panel in frozen]
        for current, previous in zip(pair, old, strict=True):
            for key in ("state", "projection"):
                if current["stages"][key] != previous["stages"][key]:
                    raise ValueError(f"causal replay changed Block 2 stock {key} on rank {rank}")
            if current["accepted"] != previous["accepted"]:
                raise ValueError("accepted-history length changed")
            if rank == 1 and current["stages"] != previous["stages"]:
                raise ValueError("rank-one local GDN arithmetic changed")
        states.append({site: sorted(name for name in fields if fields[name] != pair[1]["stages"][site][name])
                       for site, fields in pair[0]["stages"].items()})
    return dict(solo=solo.parent.name, mixed=mixed.parent.name,
                certified_words=sum(row["words"] for row in accounting),
                reference_sha256=sha(reference), stock_differences_vs_reference=comparisons,
                rank_differences_after_intervention=states,
                historical_first_wire_difference=read(frozen_receipt)["first_divergent_wire"]["position"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "checkpoint", "frozen_receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(assess(**vars(args)), indent=2))

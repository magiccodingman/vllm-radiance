"""Locate the held-out Qwen3.8 difference beyond the verified GDN output."""

import argparse
import json
from pathlib import Path
import re

from assess_qwen38_holdout_conv_live import grade
from assess_qwen38_native_verifier import load_steps

ORDER = ("post-attention-norm-input", "post-attention-norm-output", "mlp-input", "mlp-output")


def focal(value, index, positions):
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("unexpected bridge fingerprint representation")
    if value and isinstance(value[0], str):
        if len(value) != len(positions) or any(not re.fullmatch(r"[a-f0-9]{64}", item) for item in value):
            raise ValueError("bridge fingerprint sequence does not cover the observed positions")
        return value[index]
    return [focal(part, index, positions) for part in value]


def read(root, mode, rank, position):
    path = root / "capture" / mode / f"heldout-mlp-bridge-rank{rank}.json"
    event = json.loads(path.read_bytes())
    positions = event["positions"]
    if ((event["rank"], event["step"]) != (rank, 1) or len(set(positions)) != len(positions)
            or (mode == "control" and positions != [position])
            or (mode == "mtp" and len(positions) != 4)
            or tuple(event["bridge"]) != ORDER):
        raise ValueError(f"mismatched {mode} bridge rank, step, stages or positions")
    return {stage: focal(event["bridge"][stage], positions.index(position), positions) for stage in ORDER}


def assess(root, stock, joint):
    verified = grade(root, stock, joint=True, layer=1)
    if json.loads((root / "control.json").read_bytes()) != json.loads((joint / "control.json").read_bytes()):
        raise ValueError("bridge observer changed the corrected serial response receipt")
    observations = []
    for lane in verified["ranks"]:
        rank, position = lane["rank"], lane["position"]
        if not all(lane["stages_exact_to_mtp"].values()):
            raise ValueError("layer-one GDN equality did not survive added observer")
        if load_steps(root, "control", rank) != load_steps(joint, "control", rank):
            raise ValueError("bridge observer changed the corrected serial raw trace")
        a, b = (read(root, mode, rank, position) for mode in ("control", "mtp"))
        exact = {stage: a[stage] == b[stage] for stage in ORDER}
        observations.append(dict(rank=rank, position=position, gdn_exact=True, stages_exact=exact,
                                 logits_exact=lane["logits_exact_to_mtp"],
                                 first_difference=next((stage for stage in ORDER if not exact[stage]), None)))
    return dict(run=root.name, stock=stock.name, joint=joint.name, restored_stream=True,
                frozen_verifier_exact=True, observations=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "joint"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(**vars(args)), indent=2))

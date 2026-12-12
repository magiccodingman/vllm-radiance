"""Admit passive layer-four evidence only after full validated predecessor replay."""

import argparse, json
from pathlib import Path
from assess_qwen38_layer1_probe import stages
from assess_qwen38_position15 import read, partition, view_at
from assess_qwen38_layer2_joint import assess as joint
from assess_qwen38_layer2_packet import qualify as packet

SCOPES = {
    "control": (
        "ie026-q38-l2joint-LvOqtX3f",
        "0fd3e5967e55c19aa48677ddd16d71dd570aeac2e0afc945aed08e1a6f071d6f",
    ),
    "mtp": (
        "ie026-q38-l2rec-mtp-WSBXsqR3",
        "4b554e441aa270bad016787459dbddc4f16e91db78e36b3a79f337ed7a3a4b9f",
    ),
}


def qualify(root, role, contract, *, scopes=SCOPES):
    root = root.resolve()
    historical, sha = scopes[role]
    old = root.parent / historical
    if role == "control":
        joint(root, contract, manifest_sha=sha)
    else:
        packet(root, manifest_sha=sha)
    cap = root / "capture" / role
    baseline = old / "capture" / role
    if read(root / f"{role}.json") != read(old / f"{role}.json"):
        raise ValueError("previous wire drift")
    obs = []
    for rank in (0, 1):
        for k in ("rank", "layers-rank", "gdn0-rank", "layer1-rank"):
            name = f"{k}{rank}.jsonl"
            left = read(cap / name)
            right = read(baseline / name)
            if role == "control" and k == "gdn0-rank":
                # The full joint grader above binds each request's scratch slot to its own
                # raw file. Historical scratch IDs need not recur across independently restored workers.
                for records in (left, right):
                    for group in partition(records):
                        for item in group:
                            for n in (
                                "layer2_joint_recurrent",
                                "layer2_serial_recurrent",
                            ):
                                if n in item["states"]:
                                    item["states"][n].pop("slot")
            if left != right:
                raise ValueError("previous worker history changed: " + name)
        rows = read(cap / f"layer4-rank{rank}.jsonl")
        if (
            len(rows) != (2 if role == "control" else 1)
            or any(v != rows[0] for v in rows)
            or (rows[0]["rank"], rows[0]["position"], rows[0]["index"], rows[0]["role"])
            != (rank, 15, int(role == "mtp"), role)
        ):
            raise ValueError("missing bound focal row")
        obs.append(stages(rows[0]))
    return obs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contract", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("mtp", type=Path, nargs="?")
    a = p.parse_args()
    l = qualify(a.target, "control", a.contract)
    if a.mtp:
        r = qualify(a.mtp, "mtp", a.contract)
        print(
            json.dumps(
                [
                    {k: v == y[k] for k, v in x.items()}
                    for x, y in zip(l, r, strict=True)
                ],
                indent=2,
            )
        )
    else:
        print(json.dumps({"target_admitted": True, "ranks": len(l)}))

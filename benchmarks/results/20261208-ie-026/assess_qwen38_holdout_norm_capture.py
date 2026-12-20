"""Bind the position-12 normalization operands to the accepted decoder trace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat

import torch

from assess_qwen38_holdout_mlp_bridge import assess, read


def digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def capture(root, role, rank):
    rows = 1 if role == "control" else 4
    path = root / "capture" / role / f"norm12-l1-rank{rank}.pt"
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 1024**2:
        raise ValueError("invalid private normalization capture")
    frame = torch.load(path, weights_only=True, map_location="cpu")
    if (frame["rank"], frame["role"], frame["packet"]) != (rank, role, list(range(12, 12 + rows))):
        raise ValueError("normalization capture ownership changed")
    data = frame["operands"]
    width, = data["weight"].shape
    if (not 1 <= width <= 16384 or set(data) != {"hidden", "residual", "weight", "normalized", "added"}
            or any(tensor.dtype != torch.bfloat16 or not tensor.isfinite().all()
                   or (key != "weight" and tensor.shape != (rows, width))
                   for key, tensor in data.items())):
        raise ValueError("unexpected normalization tensor descriptor")
    bridge = read(root, role, rank, 12)
    incoming = bridge["post-attention-norm-input"]
    if incoming != [[digest(data["hidden"][0]), digest(data["residual"][0])], []]:
        raise ValueError("captured input words differ from bridge fingerprints")
    if bridge["post-attention-norm-output"] != [digest(data["normalized"][0]), digest(data["added"][0])]:
        raise ValueError("captured output words differ from bridge fingerprints")
    return frame, sha256(path.read_bytes()).hexdigest()


def review(root, stock, joint):
    result = assess(root, stock, joint)
    for row in result["observations"]:
        rank = row["rank"]
        (a, ad), (b, bd) = [capture(root, role, rank) for role in ("control", "mtp")]
        left, right = a["operands"], b["operands"]
        if (not 0 < a["eps"] == b["eps"] or any(
            digest(left[key][0]) != digest(right[key][0]) for key in ("hidden", "residual")
        ) or digest(left["weight"]) != digest(right["weight"])):
            raise ValueError("serial and MTP operands do not bind the same normalization")
        differences = {key: int((left[key][0].view(torch.int16) != right[key][0].view(torch.int16)).sum())
                       for key in ("normalized", "added")}
        if not any(differences.values()):
            raise ValueError("captured tensors did not reproduce the observed difference")
        row.update(captures={"control": ad, "mtp": bd}, differences=differences,
                   width=left["weight"].numel(), eps=a["eps"], operands_exact=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "joint"):
        parser.add_argument(name, type=Path)
    print(json.dumps(review(**vars(parser.parse_args())), indent=2))

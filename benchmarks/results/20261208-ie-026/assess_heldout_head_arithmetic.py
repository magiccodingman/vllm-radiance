"""Independently certify stock held-out vocabulary projections against checkpoint weights."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_head_boundary import assess as assess_boundary
from assess_successor_lm_head import ROWS, VOCAB, WIDTH, certify_fp64_bf16_projection, digest


def assess(root, stock, predecessor, checkpoint):
    return assess_arithmetic(root / "panel-1/observer", checkpoint, assess_boundary(root, stock, predecessor))


def assess_arithmetic(observer, checkpoint, report):
    name = "lm_head.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as shard:
        weights = shard.get_slice(name)
        if weights.get_shape() != [2 * VOCAB, WIDTH]:
            raise ValueError("unexpected checkpoint vocabulary layout")
        for rank, arm in report["ranks"].items():
            frames = []
            for case, boundaries in zip(arm["receipts"], arm["final_boundaries"], strict=True):
                step = case["step"]
                path = observer / f"heldout-lm-head-rank-{rank}-step-{step:03}.pt"
                frame = torch.load(BytesIO(private_bytes(path, 3 * 1024**2)),
                                   weights_only=True, map_location="cpu")
                for field, shape in (("hidden", (ROWS, WIDTH)), ("local", (ROWS, VOCAB))):
                    tensor = frame[field]
                    if (tensor.dtype != torch.bfloat16 or tensor.shape != shape
                            or [digest(row) for row in tensor] != boundaries[f"lm-head.{field}"]):
                        raise ValueError(f"unexpected or unauthenticated {field} in {path.name}")
                frames.append(frame)
            solo = frames[0]
            input_sha = digest(solo["hidden"])
            if any(digest(frame["hidden"]) != input_sha for frame in frames):
                raise ValueError("stock head operands differ across the held-out placements")
            reference = torch.empty_like(solo["local"])
            weight_digest = hashlib.sha256()
            fallback = 0
            for start in range(0, VOCAB, 512):
                stop = min(start + 512, VOCAB)
                tile = weights[rank * VOCAB + start:rank * VOCAB + stop].contiguous()
                if tile.dtype != torch.bfloat16:
                    raise ValueError("expected BF16 checkpoint head weights")
                weight_digest.update(tile.view(torch.uint8).numpy())
                exact, proof = certify_fp64_bf16_projection(solo["hidden"], tile)
                if proof["failed_coordinates"]:
                    raise ValueError("independent vocabulary reference could not certify every coordinate")
                reference[:, start:stop].copy_(exact)
                fallback += proof["exact_rational_checks"]
            weight_sha = weight_digest.hexdigest()
            if any(frame["weight_sha256"] != weight_sha for frame in frames):
                raise ValueError("loaded vocabulary shard differs from checkpoint")
            arm["head_arithmetic"] = dict(
                input_sha256=input_sha, weight_sha256=weight_sha,
                reference_sha256=digest(reference), certified_words=ROWS * VOCAB,
                exact_rational_checks=fallback, frames=[
                    dict(step=case["step"], stock_sha256=digest(frame["local"]),
                         stock_vs_solo=(frame["local"].view(torch.int16)
                                        != solo["local"].view(torch.int16)).count_nonzero(dim=1).tolist(),
                         stock_vs_exact=(frame["local"].view(torch.int16)
                                         != reference.view(torch.int16)).count_nonzero(dim=1).tolist())
                    for case, frame in zip(arm["receipts"], frames, strict=True)
                ],
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "predecessor", "checkpoint"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.predecessor, args.checkpoint), indent=2))

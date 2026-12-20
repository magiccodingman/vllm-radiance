"""Qualify the private packed layer-zero HC captures against exact BF16 arithmetic."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import partition_counts, private_bytes
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qwen4_hc_projection import digest, load_weight


def read(path):
    return json.loads(path.read_text())


def capture(root, rank, step, weight_digest, branch, layer):
    observer = root / "panel-3/observer"
    trace = read(observer / f"target-layer-rank-{rank}-step-{step:03}.json")
    label = f"successor-hc{layer}" if layer in (21, 27, 31) else "successor-hc"
    path = observer / f"{label}-rank-{rank}-step-{step:03}.pt"
    payload = torch.load(BytesIO(private_bytes(path, 256 * 1024)),
                         map_location="cpu", weights_only=True)
    if set(payload) != {"normalized", "packed", "weight_sha256"}:
        raise ValueError("unexpected private operand bundle")
    if payload["weight_sha256"] != weight_digest:
        raise ValueError("loaded packed weight differs from independently reconstructed checkpoint")
    prefix = f"successor.layer{layer}."
    norm, down = ("hc_norm", "hc_down") if branch == "attn" else ("mlp.norm", "mlp.down")
    for field, width, site in (("normalized", 8192, norm), ("packed", 272, down)):
        tensor = payload[field]
        if (tensor.shape != (4, width) or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()):
            raise ValueError(f"invalid {field} descriptor")
        focal = tensor[:, :256] if field == "packed" else tensor
        if layer in (21, 27, 31):
            stem = "layer21.hc_" if layer == 21 else f"layer{layer}.attn_hc_"
            name = stem + ("norm" if field == "normalized" else "down")
            boundary = read(observer / f"successor-tail-{name}-rank-{rank}.json")
            if (boundary["rank"], boundary["step"], boundary["site"]) != (rank, step, name):
                raise ValueError(f"block-{layer} HC tap geometry differs from its receipt")
            expected = boundary["sha256"]
        else:
            expected = trace["sites"][prefix + site]
        if [digest(row) for row in focal] != expected:
            raise ValueError(f"private {field} differs from the passive boundary hashes")
    return payload["normalized"], payload["packed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--branch", choices=("attn", "mlp"), default="attn")
    parser.add_argument("--layer", type=int, choices=(0, 3, 21, 27, 31), default=0)
    args = parser.parse_args()
    if args.layer == 21 and args.branch != "mlp":
        parser.error("block 21 is scoped to the MLP HyperConnection")
    if args.layer in (27, 31) and args.branch != "attn":
        parser.error(f"block {args.layer} is scoped to the attention HyperConnection")
    torch.set_num_threads(1)
    weight, components = load_weight(args.checkpoint, branch=args.branch, layer=args.layer)
    weight_digest = digest(weight)
    position = 56 if args.layer == 31 else 53
    exact_rows = None
    verified_input = None
    cells = []
    for rank in (0, 1):
        sx, sy = capture(args.solo, rank, 5, weight_digest, args.branch, args.layer)
        mx, my = capture(args.mixed, rank, 8, weight_digest, args.branch, args.layer)
        inputs = sx.view(torch.uint16).numpy()
        if not np.array_equal(inputs, mx.view(torch.uint16).numpy()):
            raise ValueError("solo and mixed normalized operands differ")
        if exact_rows is None:
            verified_input = inputs.copy()
            tiles = list(certified_tiles(inputs, weight.view(torch.uint16).numpy()))
            exact_rows = np.concatenate([values for _, values, _ in tiles])
            fallback_words = sum(fallback for _, _, fallback in tiles)
        elif not np.array_equal(verified_input, inputs):
            raise ValueError("replicated normalized operands differ across ranks")
        a, b = (y.view(torch.uint16).numpy() for y in (sy, my))
        differing_positions = [53 + i for i in range(4) if np.any(a[i, :256] != b[i, :256])]
        if differing_positions != [position]:
            raise ValueError("stock low-rank mismatch moved outside the declared witness")
        cells.append({
            "rank": rank,
            "normalized_rows_sha256": digest(sx),
            "packed_solo_sha256": digest(sy),
            "packed_mixed_sha256": digest(my),
            "stock_solo_vs_mixed": partition_counts(a, b),
            "exact_vs_stock_solo": partition_counts(exact_rows, a),
            "exact_vs_stock_mixed": partition_counts(exact_rows, b),
            "stock_low_rank_differing_positions": differing_positions,
        })
    reference = exact_rows[position - 53, :256].copy().tobytes()
    receipt = {
        "branch": args.branch,
        "layer": args.layer,
        "weight_sha256": weight_digest,
        "components": components,
        f"reference_low_rank_at_position_{position}_sha256": sha256(reference).hexdigest(),
        "exact_packed_words": exact_rows.size,
        "integer_fallback_words": fallback_words,
        "cells": cells,
    }
    args.plan.mkdir(mode=0o700)
    for filename, payload in ((f"position{position}.raw", reference), ("receipt.json", json.dumps(receipt).encode())):
        fd = os.open(args.plan / filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

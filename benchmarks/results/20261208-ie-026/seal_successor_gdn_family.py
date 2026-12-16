"""Seal complete independent references for authenticated GDN operands."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from assess_verifier_successor_qsa3_reference import out_weight, read
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import digest


def seal(model, output, cases):
    torch.set_num_threads(1)
    entries = []
    for layer, kind, solo, mixed in cases:
        for rank in (0, 1):
            weight = (checkpoint_weight(model, rank, layer=layer) if kind == "qkvz" else
                      out_weight(model, rank, layer=layer, projection="linear_attn.out_proj"))
            fingerprint = digest(weight)
            left, stock_solo = read(solo, rank, kind, False, fingerprint, family=f"gdn{layer}")
            right, stock_mixed = read(mixed, rank, kind, True, fingerprint, family=f"gdn{layer}")
            if not np.array_equal(left, right):
                raise ValueError(f"block {layer} rank {rank} {kind} has unmatched operands")
            tiles = list(certified_tiles(left, weight.view(torch.uint16).numpy()))
            exact = np.concatenate([tile for _, tile, _ in tiles])
            entries.append({
                "layer": layer, "rank": rank, "kind": kind,
                "solo": str(solo), "mixed": str(mixed),
                "weight_sha256": fingerprint, "input_sha256": sha256(left.tobytes()).hexdigest(),
                "exact_sha256": sha256(exact.tobytes()).hexdigest(), "words": exact.size,
                "stock_shape_differences": int(np.count_nonzero(stock_solo != stock_mixed)),
                "solo_exact_differences": int(np.count_nonzero(stock_solo != exact)),
                "mixed_exact_differences": int(np.count_nonzero(stock_mixed != exact)),
                "integer_fallback_words": sum(count for _, _, count in tiles),
            })
    with output.open("x") as stream:
        json.dump({"checkpoint": str(model), "cells": entries}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", nargs=4, action="append", required=True,
                        metavar=("LAYER", "KIND", "SOLO", "MIXED"))
    args = parser.parse_args()
    cases = [(int(layer), kind, Path(solo), Path(mixed)) for layer, kind, solo, mixed in args.case]
    if any(kind not in ("qkvz", "out") for _, kind, _, _ in cases):
        parser.error("KIND must be qkvz or out")
    seal(args.model, args.output, cases)

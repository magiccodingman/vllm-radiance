"""Check matched shared-expert projections against independently rounded BF16."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from assess_verifier_successor_qsa3_reference import read
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qsa3_qkv import digest


def checkpoint_weight(model, rank, kind, *, layer=3):
    prefix = f"model.language_model.layers.{layer}.mlp."
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def load(suffix, shape):
        key = prefix + suffix + ".weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as source:
            tensor = source.get_tensor(key)
        if tensor.shape != shape or tensor.dtype != torch.bfloat16:
            raise ValueError("shared checkpoint descriptor differs")
        return tensor

    shard = slice(256 * rank, 256 * (rank + 1))
    if kind == "gate-up":
        return torch.cat([load(f"shared_expert.{part}_proj", (512, 2048))[shard] for part in ("gate", "up")])
    if kind == "down":
        return load("shared_expert.down_proj", (2048, 512))[:, shard].contiguous()
    return load("shared_expert_gate", (1, 2048))


def assess(solo, mixed, model, plan, *, layer=3):
    torch.set_num_threads(1)
    cells, payloads = [], {}
    kinds = ("gate-up", "down", "gate") if layer == 3 else ("gate-up",)
    for kind in kinds:
        for rank in (0, 1):
            weight = checkpoint_weight(model, rank, kind, layer=layer)
            weight_hash = digest(weight)
            x, a = read(solo, rank, kind, False, weight_hash, family=f"shared{layer}")
            y, b = read(mixed, rank, kind, True, weight_hash, family=f"shared{layer}")
            matched = [row for row in range(4) if np.array_equal(x[row], y[row])]
            if not matched:
                cells.append(dict(kind=kind, rank=rank, weight_sha256=weight_hash,
                                  unequal_input_positions=[53, 54, 55, 56], matched_input_evidence=[]))
                continue
            tiles = list(certified_tiles(x[matched], weight.view(torch.uint16).numpy()))
            exact = np.concatenate([values for _, values, _ in tiles])
            evidence = []
            for row, ref in zip(matched, exact, strict=True):
                different = int(np.count_nonzero(a[row] != b[row]))
                result = dict(position=53 + row, stock_solo_vs_mixed=different,
                              exact_vs_solo=int(np.count_nonzero(ref != a[row])),
                              exact_vs_mixed=int(np.count_nonzero(ref != b[row])))
                if different:
                    blob = ref.tobytes()
                    payloads[f"{kind}-rank-{rank}-position-{53 + row}.raw"] = blob
                    result.update(canonical_sha256=sha256(blob).hexdigest(),
                                  input_sha256=sha256(x[row].tobytes()).hexdigest(),
                                  solo_stock_sha256=sha256(a[row].tobytes()).hexdigest(),
                                  mixed_stock_sha256=sha256(b[row].tobytes()).hexdigest())
                evidence.append(result)
            cells.append(dict(kind=kind, rank=rank, weight_sha256=weight_hash,
                              unequal_input_positions=[53 + row for row in range(4) if row not in matched],
                              certified_words=exact.size, integer_fallback_words=sum(n for _, _, n in tiles),
                              matched_input_evidence=evidence))
            if layer == 37 and len(matched) == len(x):
                cells[-1].update(layer=layer, solo=str(solo), mixed=str(mixed),
                                 words=exact.size, input_sha256=sha256(x.tobytes()).hexdigest(),
                                 exact_sha256=sha256(exact.tobytes()).hexdigest())
    report = {"layer": layer, "cells": cells}
    plan.mkdir(mode=0o700)
    payloads["receipt.json"] = json.dumps(report).encode()
    for name, blob in payloads.items():
        fd = os.open(plan / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "model", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(3, 37), default=3)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.model, args.plan, layer=args.layer), indent=2))

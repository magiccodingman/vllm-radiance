"""Check the block-four GDN TP output projection on matched live operands."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_verifier_successor_qsa3_reference import out_weight, read
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qsa3_qkv import digest


def assess(solo, mixed, model, plan):
    torch.set_num_threads(1)
    cells, payloads = [], {}
    for rank in (0, 1):
        weight = out_weight(model, rank, layer=4, projection="linear_attn.out_proj")
        weight_hash = digest(weight)
        x, a = read(solo, rank, "out", False, weight_hash, family="gdn4")
        y, b = read(mixed, rank, "out", True, weight_hash, family="gdn4")
        if not np.array_equal(x, y):
            raise ValueError("normalized output-projection operands differ")
        tiles = list(certified_tiles(x, weight.view(torch.uint16).numpy()))
        exact = np.concatenate([values for _, values, _ in tiles])
        rows = []
        for i, ref in enumerate(exact):
            different = int(np.count_nonzero(a[i] != b[i]))
            result = dict(position=53 + i, stock_solo_vs_mixed=different,
                          exact_vs_solo=int(np.count_nonzero(a[i] != ref)),
                          exact_vs_mixed=int(np.count_nonzero(b[i] != ref)))
            if different:
                payload = ref.tobytes()
                payloads[f"rank-{rank}-position-{53 + i}.raw"] = payload
                result.update(canonical_sha256=sha256(payload).hexdigest(),
                              input_sha256=sha256(x[i].tobytes()).hexdigest(),
                              solo_stock_sha256=sha256(a[i].tobytes()).hexdigest(),
                              mixed_stock_sha256=sha256(b[i].tobytes()).hexdigest())
            rows.append(result)
        cells.append(dict(rank=rank, weight_sha256=weight_hash,
                          certified_words=exact.size, integer_fallback_words=sum(n for _, _, n in tiles),
                          matched_input_evidence=rows))
    report = {"layer": 4, "cells": cells}
    plan.mkdir(mode=0o700)
    payloads["receipt.json"] = json.dumps(report).encode()
    for name, payload in payloads.items():
        fd = os.open(plan / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "model", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.model, args.plan), indent=2))

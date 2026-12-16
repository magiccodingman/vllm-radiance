"""Certify authenticated layer-two QKVZ captures using the pinned checkpoint shards."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_layer2_qkvz_native import checkpoint_weight, sha


def capture(root, rank, mixed):
    obs = root / "panel-3/observer"
    step, rows, slot = (8, 8, 1) if mixed else (5, 4, 0)
    start = 4 * slot
    base = obs / f"gdn2-qkvz-successor-rank-{rank}-m{rows}-start{start}"
    meta = json.loads(base.with_suffix(".json").read_bytes())
    packet = json.loads((obs / f"packet-rank-{rank}-step-{step:03}.json").read_bytes())
    if ((meta["rank"], meta["step"], meta["rows"], meta["focal_start"]) != (rank, step, rows, start)
            or packet["successor_slot"] != slot or meta["owner"] != packet["owners"][slot]
            or packet["positions"][start:start + 4] != [53, 54, 55, 56]):
        raise ValueError("packed projection capture changed owner or geometry")
    frame = torch.load(BytesIO(private_bytes(base.with_suffix(".pt"), 256 * 1024)),
                       map_location="cpu", weights_only=True)
    if set(frame) != {"input", "stock"}:
        raise ValueError("unexpected packed projection bundle")
    for key, width in (("input", 2048), ("stock", 6144)):
        value = frame[key]
        if value.shape != (4, width) or value.dtype != torch.bfloat16 or sha(value) != meta[f"{key}_sha256"]:
            raise ValueError(f"invalid packed projection {key}")
    return frame, meta


def words_by_position(a, b):
    return {
        name: {53 + i: int(np.count_nonzero(x[i] != y[i])) for i in range(4)}
        for name, x, y in (("qkv", a[:, :4096], b[:, :4096]), ("z", a[:, 4096:], b[:, 4096:]))
    }


def assess(solo, mixed, model, plan):
    torch.set_num_threads(1)
    cells, payloads = [], {}
    for rank in (0, 1):
        a, am = capture(solo, rank, False)
        b, bm = capture(mixed, rank, True)
        weight = checkpoint_weight(model, rank)
        digest = sha(weight)
        if (digest != am["weight_sha256"] or digest != bm["weight_sha256"]
                or not torch.equal(a["input"].view(torch.int16), b["input"].view(torch.int16))):
            raise ValueError("QKVZ weight or input differs across placements")
        tiles = list(certified_tiles(a["input"].view(torch.uint16).numpy(),
                                    weight.view(torch.uint16).numpy()))
        exact = np.concatenate([data for _, data, _ in tiles])
        left, right = (f["stock"].view(torch.uint16).numpy() for f in (a, b))
        deltas = words_by_position(left, right)
        if [pos for pos, count in deltas["z"].items() if count] != [55]:
            raise ValueError("the gate divergence moved outside the frozen witness")
        payload = exact[2, 4096:].tobytes()
        payloads[f"z-position55-rank-{rank}.raw"] = payload
        cells.append({
            "rank": rank, "weight_sha256": digest, "input_sha256": am["input_sha256"],
            "solo_stock_sha256": am["stock_sha256"], "mixed_stock_sha256": bm["stock_sha256"],
            "certified_words": exact.size, "integer_fallback_words": sum(n for _, _, n in tiles),
            "z_position55_sha256": sha256(payload).hexdigest(),
            "stock_solo_vs_mixed": deltas,
            "exact_vs_stock_solo": words_by_position(exact, left),
            "exact_vs_stock_mixed": words_by_position(exact, right),
        })
    result = {"layer": 2, "position": 55, "cells": cells}
    plan.mkdir(mode=0o700)
    payloads["receipt.json"] = json.dumps(result).encode()
    for name, payload in payloads.items():
        fd = os.open(plan / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "model", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.model, args.plan), indent=2))

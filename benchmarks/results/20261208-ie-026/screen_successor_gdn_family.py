"""Replay certified dense descriptors on authenticated verifier rows."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn.functional import linear

from assess_verifier_successor_qsa3_reference import out_weight, read
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import digest


def elapsed_us(operation):
    operation()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(20):
        operation()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 50


def screen(case, checkpoint):
    layer, rank, kind = (case[key] for key in ("layer", "rank", "kind"))
    if kind == "gate-up":
        from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_weight

        weight = shared_weight(checkpoint, rank, kind, layer=layer)
        family = f"shared{layer}"
    else:
        weight = (checkpoint_weight(checkpoint, rank, layer=layer) if kind == "qkvz" else
                  out_weight(checkpoint, rank, layer=layer, projection="linear_attn.out_proj"))
        family = f"gdn{layer}"
    fingerprint = digest(weight)
    if fingerprint != case["weight_sha256"]:
        raise ValueError("checkpoint weight differs from the independent reference")
    if "observer" in case:
        from assess_heldout_qsa7 import capture

        frames = [
            capture(Path(case["observer"]), rank, *placement, fingerprint, family=family, kind=kind)
            for placement in case["placements"]
        ]
        if any(identity != frames[0][0] for identity, _ in frames):
            raise ValueError("held-out projection history differs by placement")
        solo, mixed = (frame["input"].view(torch.uint16).numpy() for _, frame in frames)
    else:
        solo, _ = read(Path(case["solo"]), rank, kind, False, fingerprint, family=family)
        mixed, _ = read(Path(case["mixed"]), rank, kind, True, fingerprint, family=family)
    if not np.array_equal(solo, mixed) or digest(torch.from_numpy(solo)) != case["input_sha256"]:
        raise ValueError("focal operand differs from the independent reference")
    width, inner = weight.shape
    focal_cpu = torch.from_numpy(solo.copy()).view(torch.bfloat16)
    with torch.cuda.device(rank):
        weight = weight.to(f"cuda:{rank}")
        focal = focal_cpu.to(weight.device)
        results = []
        for rows, start in ((4, 0), (8, 4), (8, 0)):
            # Peer rows are deterministic and deliberately differ from the focal order.
            pack = focal if rows == 4 else torch.cat((focal.flip(0), focal) if start else (focal, -focal.flip(0)))
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner, fallback_capacity=rows * width // 8)
            if descriptor.workspace_bytes(rows) > 64 * 1024**2:
                raise ValueError("descriptor would exceed the isolated workspace cap")
            plan = PreparedProjection(descriptor, weight, rows)
            result = plan.run(pack)
            if not torch.isfinite(result).all().item():
                raise ValueError("certified candidate rejected at least one output")
            exact_hash = digest(result[start:start + 4].cpu())
            if exact_hash != case["exact_sha256"]:
                raise ValueError(f"Certified candidate mismatch: {layer}/{kind}/{rank}, M={rows}, start={start}")
            candidate_us, dense_us = [], []
            for _ in range(3):
                dense_us.append(elapsed_us(lambda: linear(pack, weight)))
                candidate_us.append(elapsed_us(lambda: plan.run(pack)))
            results.append({
                "rows": rows, "focal_start": start, "focal_sha256": exact_hash,
                "workspace_bytes": plan.workspace_bytes,
                "prepared_candidate_us": median(candidate_us),
                "torch_linear_us": median(dense_us),
            })
            del plan, result
    return {**{key: case[key] for key in ("layer", "rank", "kind", "words", "exact_sha256")},
            "geometries": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shared37", action="store_true")
    mode.add_argument("--late-qkvz", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ref = json.loads(args.reference.read_text())
    if torch.cuda.device_count() != 2:
        raise ValueError("expected both physical GPUs")
    if args.shared37:
        cells = {(c["layer"], c["rank"], c["kind"]) for c in ref["cells"]}
        if len(ref["cells"]) != 2 or cells != {(37, 0, "gate-up"), (37, 1, "gate-up")}:
            raise ValueError("expected both sealed block-37 checkpoint shards")
    elif args.late_qkvz:
        cells = {(c["layer"], c["rank"], c["kind"]) for c in ref["cells"]}
        if len(ref["cells"]) != 4 or cells != {
            (layer, rank, "qkvz") for layer in (37, 38) for rank in (0, 1)
        }:
            raise ValueError("expected both ranks of the late GDN QKVZ held-out panel")
    elif len(ref["cells"]) != 12 or any(c["kind"] not in ("qkvz", "out") for c in ref["cells"]):
        raise ValueError("expected twelve sealed GDN descriptor cells")
    print(json.dumps({"peer_source": "synthetic relocation controls",
                      "timing_control": "paired eager torch linear, excluding plan construction",
                      "cells": [screen(case, args.checkpoint) for case in ref["cells"]]}, indent=2))

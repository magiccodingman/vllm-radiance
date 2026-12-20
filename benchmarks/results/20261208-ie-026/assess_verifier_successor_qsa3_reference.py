"""Certify QSA and GDN projections on authenticated matched successor operands."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import checkpoint_qkv, digest


GDN_LAYERS = (9, 10, 12, 13, 14, 16)
QSA_LAYERS = (3, 7, 15)


def out_weight(model, rank, *, layer=3, projection="self_attn.o_proj"):
    key = f"model.language_model.layers.{layer}.{projection}.weight"
    name = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(model / name, framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(key)
    if weight.shape != (2048, 4096) or weight.dtype != torch.bfloat16:
        raise ValueError("unexpected QSA output checkpoint descriptor")
    return weight[:, rank * 2048:(rank + 1) * 2048].contiguous()


def read(root, rank, kind, mixed, weight_hash, *, family="qsa3"):
    obs = root / "panel-3/observer"
    step, rows, slot = (8, 8, 1) if mixed else (5, 4, 0)
    start = slot * 4
    base = obs / f"{family}-{kind}-successor-rank-{rank}-m{rows}-start{start}"
    meta = json.loads(base.with_suffix(".json").read_text())
    packet = json.loads((obs / f"packet-rank-{rank}-step-{step:03}.json").read_text())
    trace = json.loads((obs / f"target-layer-rank-{rank}-step-{step:03}.json").read_text())
    if ((meta["rank"], meta["step"], meta["rows"], meta["focal_start"]) != (rank, step, rows, start)
            or meta["owner"] != packet["owners"][slot] or packet["successor_slot"] != slot
            or packet["positions"][start:start + 4] != [53, 54, 55, 56]
            or meta["weight_sha256"] != weight_hash):
        raise ValueError("QSA capture changed geometry, owner or loaded weight")
    data = torch.load(BytesIO(private_bytes(base.with_suffix(".pt"), 256 * 1024)),
                      map_location="cpu", weights_only=True)
    if set(data) != {"input", "stock"}:
        raise ValueError("unexpected QSA capture bundle")
    if family in {f"qsa{layer}" for layer in QSA_LAYERS}:
        prefix = "qsa" if family == "qsa3" else family
        in_site, out_site = (f"{prefix}.input", f"{prefix}.raw-qkv") if kind == "qkv" else (
            f"{prefix}.projection-input", f"{prefix}.out_local",
        )
        input_width, output_width = 2048, 4608 if kind == "qkv" else 2048
    elif family == "gdn4":
        in_site, out_site = "gdn4.normalized", "gdn4.out_local"
        input_width = output_width = 2048
    elif family in {f"gdn{layer}" for layer in GDN_LAYERS}:
        qkvz_prefix = family if family == "gdn9" else family.replace("gdn", "successor.layer", 1)
        projection_input = "normalized_replayed" if family == "gdn13" else "normalized"
        in_site, out_site, output_width = {
            "qkvz": (f"{qkvz_prefix}.qkvz_input", f"{qkvz_prefix}.qkvz_raw", 6144),
            "out": (f"{family}.{projection_input}", f"{family}.out_local", 2048),
        }[kind]
        input_width = 2048
    elif family == "shared37":
        input_width, output_width = 2048, 512
        in_site, out_site = "mlp37.gate_up.input", "mlp37.gate_up.output"
    else:
        prefix = f"successor.layer3.shared.{kind}"
        in_site, out_site = f"{prefix}.input", f"{prefix}.output"
        input_width, output_width = {"gate-up": (2048, 512), "down": (256, 2048), "gate": (2048, 1)}[kind]
    for field, width, site in (("input", input_width, in_site), ("stock", output_width, out_site)):
        x = data[field]
        if family == "shared37":
            receipt = json.loads((obs / f"successor-tail-{site}-rank-{rank}.json").read_text())
            if (receipt["site"], receipt["rank"], receipt["step"]) != (site, rank, step):
                raise ValueError(f"shared37 capture has invalid boundary provenance at {site}")
            expected = receipt["sha256"]
        else:
            expected = trace["sites"][site]
        if (x.dtype != torch.bfloat16 or x.shape != (4, width)
                or digest(x) != meta[f"{field}_sha256"]
                or [digest(row) for row in x] != expected):
            raise ValueError(f"QSA {kind} {field} differs from the frozen site fingerprint")
    return tuple(data[key].view(torch.uint16).numpy() for key in ("input", "stock"))


def assess(solo, mixed, model, plan, *, out_only=False, layer=3):
    torch.set_num_threads(1)
    cells, payloads = [], {}
    is_gdn = layer in GDN_LAYERS
    family = f"gdn{layer}" if is_gdn else f"qsa{layer}"
    projections = (
        (("qkvz", checkpoint_weight), ("out", out_weight))
        if is_gdn else (("qkv", checkpoint_qkv), ("out", out_weight))
    )
    if out_only:
        projections = projections[-1:]
    for kind, loader in projections:
        for rank in range(2):
            if is_gdn and kind == "out":
                weight = out_weight(model, rank, layer=layer, projection="linear_attn.out_proj")
            else:
                weight = loader(model, rank, layer=layer)
            weight_hash = digest(weight)
            x, stock_a = read(solo, rank, kind, False, weight_hash, family=family)
            y, stock_b = read(mixed, rank, kind, True, weight_hash, family=family)
            matching = [i for i in range(4) if np.array_equal(x[i], y[i])]
            if not out_only and ((kind == "qkv" and layer != 15) or (layer == 3 and rank == 0)) and matching != list(range(4)):
                raise ValueError("matched-input QSA witness did not reproduce")
            tiles = (list(certified_tiles(x[matching], weight.view(torch.uint16).numpy()))
                     if matching else [])
            exact = np.concatenate([value for _, value, _ in tiles]) if tiles else np.empty((0, weight.shape[0]))
            evidence = []
            for row, target in zip(matching, exact, strict=True):
                counts = dict(stock_solo_vs_mixed=int(np.count_nonzero(stock_a[row] != stock_b[row])),
                              exact_vs_solo=int(np.count_nonzero(target != stock_a[row])),
                              exact_vs_mixed=int(np.count_nonzero(target != stock_b[row])))
                if kind == "qkvz":
                    counts["stock_solo_vs_mixed_qkv"] = int(np.count_nonzero(stock_a[row, :4096] != stock_b[row, :4096]))
                    counts["stock_solo_vs_mixed_z"] = int(np.count_nonzero(stock_a[row, 4096:] != stock_b[row, 4096:]))
                evidence.append(dict(position=53 + row, **counts))
                if counts["stock_solo_vs_mixed"]:
                    payload = target.tobytes()
                    name = f"{kind}-rank-{rank}-position-{53 + row}.raw"
                    payloads[name] = payload
                    evidence[-1]["canonical_sha256"] = sha256(payload).hexdigest()
                    evidence[-1]["input_sha256"] = sha256(x[row].tobytes()).hexdigest()
                    evidence[-1]["mixed_stock_sha256"] = sha256(stock_b[row].tobytes()).hexdigest()
                    evidence[-1]["solo_stock_sha256"] = sha256(stock_a[row].tobytes()).hexdigest()
            cells.append(dict(kind=kind, rank=rank, weight_sha256=weight_hash,
                              certified_words=exact.size,
                              integer_fallback_words=sum(n for _, _, n in tiles),
                              unequal_input_positions=[53 + i for i in range(4) if i not in matching],
                              matched_input_evidence=evidence))
    result = {"layer": layer, "cells": cells}
    plan.mkdir(mode=0o700)
    payloads["receipt.json"] = json.dumps(result).encode()
    for name, payload in payloads.items():
        fd = os.open(plan / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("solo", "mixed", "model", "plan"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--out-only", action="store_true")
    parser.add_argument("--layer", type=int, choices=(*QSA_LAYERS, *GDN_LAYERS), default=3)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.model, args.plan, out_only=args.out_only, layer=args.layer), indent=2))

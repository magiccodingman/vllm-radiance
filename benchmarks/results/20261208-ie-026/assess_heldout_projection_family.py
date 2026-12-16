"""Grade the held-out family sweep without substituting its results for the logit gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_qsa7_candidate import assess as grade_predecessor
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from heldout_projection_family import LAYER_GROUPS, LAYERS, QSA_LAYERS, SHARED_LAYERS
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_weight
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import checkpoint_qkv, digest


def grade(root, stock, prior, model, *, tail=False, shared=False):
    report = grade_predecessor(root, stock)
    baseline = grade_predecessor(prior, stock)
    observer = root / "panel-1/observer"
    weights = {}
    for layer in LAYERS if tail else LAYER_GROUPS[0]:
        is_qsa = layer in QSA_LAYERS
        input_kind = "qkv" if is_qsa else "qkvz"
        load_input = checkpoint_qkv if is_qsa else checkpoint_weight
        projection = "self_attn.o_proj" if is_qsa else "linear_attn.out_proj"
        for rank in (0, 1):
            weights[layer, input_kind, rank] = load_input(model, rank, layer=layer)
            weights[layer, "out", rank] = out_weight(model, rank, layer=layer, projection=projection)
    if shared:
        for layer in SHARED_LAYERS:
            for rank in (0, 1):
                weights[layer, "shared-gate-up", rank] = shared_weight(model, rank, "gate-up", layer=layer)
    certificate_cache = {}
    for rank in (0, 1):
        current, previous = (p["ranks"][rank] for p in (report, baseline))
        map_layouts = lambda arm: [(case["rows"], case["slot"], case["output_sha256"]) for case in arm["receipts"]]
        if map_layouts(current) != map_layouts(previous):
            raise ValueError("family candidate changed a required placement or prior QSA7 certificate")
        cases = []
        for witness in current["receipts"]:
            step, slot, rows = [witness[k] for k in ("step", "slot", "rows")]
            panel = {}
            for (layer, kind, device), weight in weights.items():
                if device != rank:
                    continue
                name = f"heldout-family-layer-{layer}-{kind}-rank-{rank}-step-{step:03}"
                item = read(observer / f"{name}.json")
                expected = dict(layer=layer, kind=kind, rank=rank, step=step, slot=slot, rows=rows,
                                weight_sha256=digest(weight), peers_exact=True)
                version = private_bytes(observer / f"{name}.raw", 4 * 2048 * 2, size=4 * 2048 * 2)
                if (any(item[k] != v for k, v in expected.items())
                        or hashlib.sha256(version).hexdigest() != item["input_sha256"]):
                    raise ValueError(f"family receipt failed custody at {name}")
                key = item["weight_sha256"], item["input_sha256"]
                if key not in certificate_cache:
                    source = np.frombuffer(version, dtype=np.uint16).reshape(4, 2048)
                    pieces = list(certified_tiles(source, weight.view(torch.uint16).numpy()))
                    exact = np.concatenate([part for _, part, _ in pieces])
                    certificate_cache[key] = hashlib.sha256(exact.tobytes()).hexdigest()
                if certificate_cache[key] != item["effective_sha256"]:
                    raise ValueError(f"prepared result differs from independent BF16 at {name}")
                panel[f"{layer}.{kind}"] = dict(
                    input_sha256=item["input_sha256"], digest=item["effective_sha256"],
                    stock_sha256=item["stock_sha256"],
                    words=4 * weight.shape[0], device_ms=item["prepared_gpu_ms"],
                )
            cases.append(dict(step=step, slot=slot, rows=rows, projections=panel))
        for case in cases[1:]:
            differences = {}
            stock_drift = []
            for site, value in case["projections"].items():
                reference = cases[0]["projections"][site]
                same_input = value["input_sha256"] == reference["input_sha256"]
                same_result = value["digest"] == reference["digest"]
                if same_input and value["stock_sha256"] != reference["stock_sha256"]:
                    stock_drift.append(site)
                if same_input and not same_result:
                    raise ValueError(f"equal operands violate the live family contract at {site}")
                if not same_input or not same_result:
                    differences[site] = dict(input_exact=same_input, output_exact=same_result)
            case["differences_from_solo"] = differences
            case["stock_drift_on_equal_input"] = stock_drift
        current["family"] = cases
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "stock", "prior", "model"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--tail", action="store_true")
    parser.add_argument("--shared", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(grade(args.root, args.stock, args.prior, args.model, tail=args.tail, shared=args.shared), indent=2))

"""Independently certify the live staged GDN holdout and its frozen controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture
from assess_verifier_successor_qsa3_reference import out_weight
from assess_verifier_successor_sparse_tail import GEOMETRY
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import checkpoint_qkv, digest


def verify_controls(trial, frozen, rank, step, tail):
    observer, control = (root / "panel-3/observer" for root in (trial, frozen))
    packet_name = f"packet-rank-{rank}-step-{step:03}.json"
    packet, old_packet = (read(root, packet_name) for root in (observer, control))
    if any(packet[key] != old_packet[key] for key in GEOMETRY):
        raise ValueError("focal or peer geometry changed")
    current, old = (capture(root, rank, step) for root in (trial, frozen))
    expected_added = set() if tail else {"exit.18.block"}
    if (current[2] != old[2] or set(current[0]) - set(old[0]) != expected_added
            or any(current[0].get(k) != v for k, v in old[0].items() if k != "exit.17.block")):
        raise ValueError("upstream trace or declared exit coverage changed")
    for filename in control.glob(f"successor-*-intervention-rank-{rank}.json"):
        if filename.read_bytes() != (observer / filename.name).read_bytes():
            raise ValueError("an earlier sealed substitution changed")
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            path = f"panel-3/{wave}{suffix}"
            if (trial / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError("frozen observer-off response changed")
    if tail:
        for layer in range(18, 40):
            site = f"exit.{layer:02d}.block"
            receipt = read(observer, f"successor-tail-{site}-rank-{rank}.json")
            if (receipt["rank"], receipt["step"], receipt["site"], len(receipt["sha256"])) != (rank, step, site, 4):
                raise ValueError(f"invalid late decoder exit receipt for {site}")
            current[0][site] = receipt["sha256"]
    return current


def certify(root, name, rank, layer, kind, weight):
    observer = root / "panel-3/observer"
    stem = f"successor-gdn-staged-{layer}-{kind}-rank-{rank}"
    receipt = read(observer, stem + ".json")
    if (receipt["layer"], receipt["kind"], receipt["rank"], receipt["placement"], receipt["step"],
        receipt["positions"], receipt["other_rows_exact"], receipt["weight_sha256"]) != (
            layer, kind, rank, name, {"solo": 5, "mixed": 8}[name],
            [53, 54, 55, 56], True, digest(weight)):
        raise ValueError(f"invalid live holdout receipt for {stem}")
    operand = np.frombuffer(private_bytes(observer / (stem + ".raw"), 4 * 2048 * 2),
                            dtype=np.uint16).reshape(4, 2048)
    row_hashes = lambda rows: [sha256(row.tobytes()).hexdigest() for row in rows]
    if row_hashes(operand) != receipt["input_sha256"]:
        raise ValueError("holdout operands failed receipt authentication")
    tiles = list(certified_tiles(operand, weight.view(torch.uint16).numpy()))
    exact = np.concatenate([tile for _, tile, _ in tiles])
    if row_hashes(exact) != receipt["effective_sha256"]:
        raise ValueError(f"staged holdout differs from independently rounded BF16 for {stem}")
    return {
        "input_sha256": receipt["input_sha256"], "stock_sha256": receipt["stock_sha256"],
        "effective_sha256": receipt["effective_sha256"], "words": exact.size,
        "integer_fallback_words": sum(count for _, _, count in tiles),
        "prepared_gpu_ms": receipt["prepared_gpu_ms"], "workspace_bytes": receipt["workspace_bytes"],
    }


def assess(solo, mixed, frozen_solo, frozen_mixed, checkpoint, *, tail=False):
    torch.set_num_threads(1)
    arms = (("solo", solo, frozen_solo, 5), ("mixed", mixed, frozen_mixed, 8))
    cells, ranks, restored = [], {}, {}
    layers = range(17, 40) if tail else (17, 18)
    qsa_layers = (19, 23, 27, 31, 35, 39)
    for name, root, _, _ in arms:
        stream = read(root, "restored-stream.json")
        if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
            raise ValueError(f"missing restored stream check for {name}")
        restored[name] = stream
    for rank in (0, 1):
        left, right = [verify_controls(root, frozen, rank, step, tail) for _, root, frozen, step in arms]
        ranks[rank] = {
            "exit_differences": compare(
                {site: rows for site, rows in left[0].items() if site.startswith("exit.")},
                {site: rows for site, rows in right[0].items() if site.startswith("exit.")},
            ),
            "raw_logits_equal": left[1]["hashes"]["target_logits"] == right[1]["hashes"]["target_logits"],
            "emitted_tokens_equal": left[1]["emitted_token_sha256"] == right[1]["emitted_token_sha256"],
        }
        for layer in layers:
            qsa = layer in qsa_layers
            kind_in, checkpoint_input = ("qkv", checkpoint_qkv) if qsa else ("qkvz", checkpoint_weight)
            out_site = "self_attn.o_proj" if qsa else "linear_attn.out_proj"
            for kind in (kind_in, "out"):
                weight = (checkpoint_input(checkpoint, rank, layer=layer) if kind == kind_in else
                          out_weight(checkpoint, rank, layer=layer, projection=out_site))
                results = {name: certify(root, name, rank, layer, kind, weight) for name, root, _, _ in arms}
                cells.append({"layer": layer, "kind": kind, "rank": rank, "arms": results})
    return {"ranks": ranks, "cells": cells, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tail", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed, args.checkpoint, tail=args.tail), indent=2))

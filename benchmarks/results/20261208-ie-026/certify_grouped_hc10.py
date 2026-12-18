"""Authenticate live Block 10 MLP HyperConnection projection operands."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch

from assess_first_decode_boundaries import read
from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qwen4_hc_projection import digest, load_weight
from replay_qsa3_qkv import differing


def checkpoint_up(model):
    name = "model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight"
    index = read(model / "model.safetensors.index.json")["weight_map"]
    with safe_open(model / index[name], framework="pt", device="cpu") as source:
        return source.get_tensor(name)


def certify(run, trace, model, down_payload=None):
    root = run / "observer/forced-mode"
    if trace["run"] != run.name or not trace["stock_bracket_exact"]:
        raise ValueError("The HC capture does not match the frozen live trace")
    if any(route != "decomposed" for arm in trace["hc10_routes"].values() for route in arm.values()):
        return dict(run=run.name, routes=trace["hc10_routes"], packed_projections_screened=False)

    result = {}
    for kind, weight, input_site, output_site in (
        ("down", load_weight(model, layer=10)[0], "norm", "down_packed"),
        ("up", checkpoint_up(model), "silu", "up"),
    ):
        weight_hash = digest(weight)
        ranks = {}
        for rank in (0, 1):
            frames = {}
            for placement, prefix in (("solo", "solo-"), ("grouped", "")):
                filename = root / f"{prefix}first-decode-hc10-rank-{rank}.pt"
                bundle = torch.load(BytesIO(private_bytes(filename, 128 * 1024)), weights_only=True)
                row = bundle[kind]
                sites = trace["hc10_boundaries"][placement][str(rank)]
                if (bundle["route"] != "decomposed" or row["weight_sha256"] != weight_hash
                        or row["input"].shape != (weight.shape[1],) or row["output"].shape != (weight.shape[0],)
                        or any(t.dtype != torch.bfloat16 for t in (weight, row["input"], row["output"]))
                        or digest(row["input"]) != sites[f"layer10.hc_mix.{input_site}"]["sha256"]
                        or digest(row["output"]) != sites[f"layer10.hc_mix.{output_site}"]["sha256"]):
                    raise ValueError(f"HC10 {kind} rank {rank} {placement} lost operand or checkpoint identity")
                frames[placement] = row

            a, b = frames.values()
            same_input = not differing(a["input"], b["input"])
            receipt = dict(same_input=same_input, stock_different_words=differing(a["output"], b["output"]))
            if same_input:
                canonical, proof = certify_tiled_fp64_bf16_projection(a["input"].unsqueeze(0), weight)
                certified = sum(t["fp64_interval_certified"] + t["exact_rational_checks"] for t in proof)
                if certified != weight.shape[0]:
                    raise ValueError("HC10 reference is incomplete")
                reference = canonical[0]
                receipt.update(
                    input_sha256=digest(a["input"]), reference_sha256=digest(reference),
                    certified_words=certified,
                    stock_vs_reference={p: differing(row["output"], reference) for p, row in frames.items()},
                    stock_sha256={p: digest(row["output"]) for p, row in frames.items()},
                    stock_vs_reference_indices={
                        p: (row["output"].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
                        for p, row in frames.items()
                    },
                )
                if kind == "down" and rank == 0 and down_payload is not None:
                    fd = os.open(down_payload, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(reference.contiguous().view(torch.uint8).numpy().tobytes())
            ranks[str(rank)] = receipt
        result[kind] = dict(weight_sha256=weight_hash, ranks=ranks)
    return dict(run=run.name, routes=trace["hc10_routes"], packed_projections_screened=True,
                projections=result, restored_stream=trace["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "trace", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--down-payload", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, read(args.trace), args.checkpoint, args.down_payload), indent=2))

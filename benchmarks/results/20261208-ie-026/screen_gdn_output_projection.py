"""Screen the local output projection on fixed and perturbed norm operands."""

import argparse
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

from analyze_gdn_norm_projection_sensitivity import FIXTURE_SHA256, fixture_panels, projection_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha


def evaluate(fixture, checkpoint, rank):
    (solo, perturbed), original, start = fixture_panels(fixture.read_bytes())
    offset = 4 - start
    peer = original[offset:offset+4]
    operands = (
        ("solo", solo, 0, 0),
        ("fixed-first", torch.cat((solo, peer)), 0, 0),
        ("fixed-second", torch.cat((peer, solo)), 4, 0),
        ("archived-perturbation", original, start, 1),
    )
    module = torch.nn.Module()
    stock = dispatch_unquantized_gemm()
    results = {}
    for layer in (0, 13, 30, 38):
        weight_cpu = projection_weight(checkpoint, layer, rank)
        weight = weight_cpu.cuda()
        reference, proof = certify_tiled_fp64_bf16_projection(torch.cat((solo, perturbed)), weight_cpu)
        reference = reference.split(4)
        routes = {"stock": [], "direct_linear": []}
        for label, x_cpu, focal, ref in operands:
            x = x_cpu.cuda()
            for name, value in (
                ("stock", stock(module, x, weight)),
                ("direct_linear", torch.nn.functional.linear(x, weight)),
            ):
                result = value[focal:focal+4].cpu().contiguous()
                routes[name].append((label, result, ref))
        results[layer] = {
            "rank_weight_sha256": sha(weight_cpu),
            "reference_words": sum(entry["words"] for entry in proof),
            "routes": {name: [
                {"placement": label, "output_sha256": sha(output),
                 "words_different_from_own_solo": differing(output, rows[0][1]),
                 "words_different_from_reference": differing(output, reference[ref])}
                for label, output, ref in rows
            ] for name, rows in routes.items()},
        }
    return {"rank": rank, "fixture_sha256": FIXTURE_SHA256, "activation_origin_layer": 13,
            "scope": "isolated rank-local output projection, no collective", "layers": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(evaluate(args.fixture, args.checkpoint, args.rank), indent=2))


if __name__ == "__main__":
    main()

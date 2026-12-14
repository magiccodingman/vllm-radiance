"""Screen two packed BF16 routes on the three archived focal placements."""

import argparse
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

from assess_gdn29_packed_reference import PLACEMENTS, error_envelope, load_frame
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def screen(observer, checkpoint, rank):
    weight_cpu = checkpoint_weight(checkpoint, rank, 29)
    weight = weight_cpu.to("cuda")
    layer = torch.nn.Module()
    stock = dispatch_unquantized_gemm()
    placements = []
    references = []
    candidates = {"torch_linear": [], "stock_m8": []}
    for rows, start in PLACEMENTS:
        metadata, focal, _ = load_frame(observer, rank, rows, start, weight_cpu)
        if references and sha(focal) != references[0]:
            raise ValueError("archived focal operand changed across placements")
        references.append(sha(focal))
        filename = f"gdn29-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        frame = torch.load(observer / filename, map_location="cpu", weights_only=True)
        x = frame["input"].to("cuda")
        baseline = stock(layer, x, weight)
        if sha(baseline.cpu()) != metadata["stock_sha256"]:
            raise ValueError(f"stock dispatch failed archived parity for {filename}")
        fixed_input = x if rows == 8 else torch.cat((x, torch.zeros_like(x)), dim=0)
        for name, full in (
            ("torch_linear", torch.nn.functional.linear(x, weight)),
            ("stock_m8", stock(layer, fixed_input, weight)),
        ):
            candidates[name].append(full[start:start + 4].cpu().contiguous())
        placements.append({"rows": rows, "focal_start": start,
                           "stock_sha256": metadata["stock_sha256"]})
    reference, certificate = certify_tiled_fp64_bf16_projection(focal, weight_cpu)
    return {
        "rank": rank,
        "weight_sha256": sha(weight_cpu),
        "focal_input_sha256": references[0],
        "reference_sha256": sha(reference),
        "certified_words": sum(row["words"] for row in certificate),
        "routes": {
            name: [
                {**placement, "result_sha256": sha(result),
                 "words_different_from_own_solo": differing(result, results[0]),
                 "words_different_from_reference": differing(result, reference),
                 **error_envelope(result, reference)}
                for placement, result in zip(placements, results, strict=True)
            ]
            for name, results in candidates.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(screen(args.observer, args.checkpoint, args.rank), indent=2))


if __name__ == "__main__":
    main()

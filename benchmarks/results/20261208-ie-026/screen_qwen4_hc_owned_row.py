"""Measure stock M20 with a single exact owned row and unchanged packed peers."""
import argparse
import json
from pathlib import Path

import torch
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor
from qwen_r9700_lab.linear_policy_evidence import (
    certify_tiled_fp64_bf16_projection,
    warm_gpu_median_ms,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from qualify_qwen4_hc_exact import count_diff
from replay_qwen4_hc_projection import digest, load_activations, load_weight


def evaluate(cpu_batch, weight, owner):
    rows = len(cpu_batch)
    gpu_batch = cpu_batch.cuda()
    packed = weight.cuda()
    plan = PreparedProjection(Descriptor(Arithmetic.EXACT_TILED, 256, 8192),
                              packed[:256], 1)
    ref, _ = certify_tiled_fp64_bf16_projection(cpu_batch[owner:owner + 1], weight[:256],
                                                output_tile=256)

    def stock():
        return rocm_unquantized_gemm_impl(gpu_batch, packed)

    def candidate():
        output = stock()
        output[owner:owner + 1, :256].copy_(plan.run(gpu_batch[owner:owner + 1]))
        return output

    frozen = stock().detach().cpu().clone()
    expected = frozen.clone()
    expected[owner:owner + 1, :256].copy_(ref)
    if count_diff(candidate(), expected):
        raise ValueError("owned candidate changed unrelated packed output or missed the oracle")
    torch.cuda.synchronize()
    stock_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(stock_graph):
        stock_output = stock()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        controlled = candidate()
    stock_graph.replay()
    if count_diff(stock_output, frozen):
        raise ValueError("stock graph changed packed output")
    for _ in range(2):
        graph.replay()
        if count_diff(controlled, expected):
            raise ValueError("owned graph projection differed from the exact expected panel")
    # Change live input after capture to disprove stale graph results.
    gpu_batch[owner].neg_()
    graph.replay()
    if count_diff(controlled[owner, :256], -ref[0]) != 0:
        raise ValueError("graph did not consume the changed owned row")
    gpu_batch[owner].neg_()
    graph.replay()
    if count_diff(controlled, expected):
        raise ValueError("restored graph projection drift")
    return dict(
        rows=rows, owner=owner, exact_words=256, unchanged_words=expected.numel()-256,
        stock_focal_differences=count_diff(frozen[owner, :256], ref[0]),
        canonical_sha256=digest(ref[0]), workspace_bytes=plan.workspace_bytes,
        stock_ms=warm_gpu_median_ms(stock, repetitions=11),
        owned_exact_ms=warm_gpu_median_ms(candidate, repetitions=11),
        stock_graph_ms=warm_gpu_median_ms(stock_graph.replay, repetitions=11),
        owned_exact_graph_ms=warm_gpu_median_ms(graph.replay, repetitions=11),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.cuda.set_device(args.rank)
    original = load_activations(args.capture, args.rank)["hc-normalized"]
    weights, checkpoint = load_weight(args.model)
    first = evaluate(original, weights, 0)
    last = evaluate(original.flip(0), weights, len(original) - 1)
    if first["canonical_sha256"] != last["canonical_sha256"]:
        raise ValueError("relocating the owned row changed its exact projection")
    print(json.dumps(dict(rank=args.rank, checkpoint=checkpoint, cases=[first, last]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

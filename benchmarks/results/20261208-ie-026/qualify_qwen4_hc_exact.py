"""Screen existing exact BF16 paths for K8192/N256 HC down projection."""
import argparse
import json
from pathlib import Path

import torch
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.linear_policy_evidence import (
    certify_tiled_fp64_bf16_projection,
    warm_gpu_median_ms,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from replay_qwen4_hc_projection import digest, load_activations, load_weight


def bits(value):
    return value.detach().cpu().contiguous().view(torch.int16)


def count_diff(left, right):
    return int((bits(left) != bits(right)).sum())


def run_plan(weight, packed, panels):
    results = []
    for name, inputs in panels:
        rows = len(inputs)
        gpu = inputs.cuda()
        ref, receipt = certify_tiled_fp64_bf16_projection(inputs, weight, output_tile=256)
        stock = rocm_unquantized_gemm_impl(gpu, packed)
        stock_ms = warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(gpu, packed), repetitions=7)
        for arithmetic in (Arithmetic.EXACT_FUSED, Arithmetic.EXACT_TILED):
            plan = PreparedProjection(Descriptor(arithmetic, 256, 8192), weight.cuda(), rows)
            out = plan.run(gpu).detach().cpu().clone()
            if not torch.isfinite(out).all() or count_diff(out, ref):
                raise ValueError(f"{arithmetic} failed the independent rounded reference on {name}")
            permutation = plan.run(gpu.flip(0)).detach().cpu().flip(0)
            if count_diff(out, permutation):
                raise ValueError("exact projection changed under row reversal")
            plan.run(gpu)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = plan.run(gpu)
            for _ in range(2):
                graph.replay()
                if count_diff(out, graph_output):
                    raise ValueError("exact projection changed under graph replay")
            results.append(dict(
                panel=name, rows=rows, arithmetic=arithmetic.value,
                focal_sha256=digest(out[0]), focal_word66=int(bits(out[0])[66]) & 0xffff,
                full_sha256=digest(out), exact_words=out.numel(), oracle_chunks=len(receipt),
                stock_differences=count_diff(out, stock[:, :256]),
                stock_ms=stock_ms,
                candidate_ms=warm_gpu_median_ms(lambda: plan.run(gpu), repetitions=7),
                workspace_bytes=plan.workspace_bytes,
            ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.cuda.set_device(args.rank)
    activated = load_activations(args.capture, args.rank)["hc-normalized"]
    packed, checkpoint = load_weight(args.model)
    weight = packed[:256].contiguous()
    gen = torch.Generator().manual_seed(26066)
    stress = torch.randn((20, 8192), generator=gen).to(torch.bfloat16)
    stress[0].copy_(activated[0])
    lhs = [int(x) & 0xffff for x in bits(activated[0]).tolist()]
    rhs = [int(x) & 0xffff for x in bits(weight[66]).tolist()]
    focal = exact_dot_bf16(lhs, rhs)
    rows = run_plan(weight, packed.cuda(), (("authentic-m1", activated[:1]),
                    ("authentic-m20", activated), ("independent-peers-m20", stress)))
    if any(row["focal_word66"] != focal for row in rows):
        raise ValueError("result disagrees with the independent exact integer witness")
    if len({row["focal_sha256"] for row in rows}) != 1:
        raise ValueError("focal row changed with batch extent or peer contents")
    print(json.dumps(dict(rank=args.rank, checkpoint=checkpoint, focal_exact_word66=focal,
                          results=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

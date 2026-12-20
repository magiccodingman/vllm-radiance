"""Qualify complete prepared BF16 research routes on checkpoint half packs."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import load_checkpoint_weights, same_bits
from bf16_experimental_backend import PreparedProjection
from bf16_fused_exact_prefill import run_fused
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def panel(weights, m, seed):
    n, k = weights.shape
    rng = torch.Generator().manual_seed(seed)
    inputs = torch.randn((m, k), generator=rng, dtype=torch.bfloat16).cuda()
    plans = {}
    allocator_bytes = {}
    for mode in CertifiedArithmetic:
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        plan = PreparedProjection(Descriptor(mode, n, k, fallback_capacity=m*n // 8), weights, m)
        torch.cuda.synchronize()
        allocator_bytes[mode.name.lower()] = torch.cuda.memory_allocated() - start
        plans[mode.name.lower()] = plan
    if allocator_bytes["compact"] >= allocator_bytes["staged"]:
        raise RuntimeError("prepared compact route did not save live tensor allocations")
    independent = torch.empty((m, n), device=inputs.device, dtype=inputs.dtype)
    stock_out = torch.empty_like(independent)
    run_fused(inputs, weights, independent)
    if not torch.isfinite(independent).all():
        raise RuntimeError("independent exact control rejected the fixture")
    rows = sorted({0, m // 2, m - 1})
    cols = sorted({0, n // 2, n - 1})
    raw_x, raw_w = words(inputs[rows]), words(weights[cols])
    expected = [[exact_dot_bf16(a, w) for w in raw_w] for a in raw_x]
    if words(independent[rows][:, cols]) != expected:
        raise RuntimeError("independent packed GPU reference disagrees with Python")

    def stock():
        torch.mm(inputs, weights.T, out=stock_out)

    eager = dict(stock=stock)
    replay = {}
    for name, plan in plans.items():
        def operation(plan=plan):
            plan.run(inputs)

        eager[name] = operation
        operation()
        if not same_bits(independent, plan.output):
            raise RuntimeError(f"{name} differs from the independent exact reference")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        inputs[-1].neg_()
        graph.replay()
        if same_bits(independent[-1], plan.output[-1]) or not same_bits(independent[:-1], plan.output[:-1]):
            raise RuntimeError(f"{name} failed graph mutation or peer isolation")
        inputs[-1].neg_()
        graph.replay()
        if not same_bits(independent, plan.output):
            raise RuntimeError(f"{name} failed full restored graph parity")
        replay[name] = graph.replay

    stock()
    stock_error = int((stock_out.view(torch.int16) != independent.view(torch.int16)).sum())
    stock_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(stock_graph):
        stock()
    replay["stock"] = stock_graph.replay
    orders = (
        ("stock", "staged", "sparse", "compact"), ("compact", "sparse", "staged", "stock"),
        ("staged", "stock", "compact", "sparse"), ("sparse", "compact", "stock", "staged"),
    )
    matched = [
        {name: dict(eager_ms=ms(eager[name]), graph_ms=ms(replay[name])) for name in order}
        for order in orders
    ]
    return dict(m=m, n=n, k=k, compared_words=m*n, python_checks=len(rows)*len(cols),
                stock_word_differences=stock_error, matched=matched,
                workspace_bytes={name: plan.workspace_bytes for name, plan in plans.items()},
                live_allocator_bytes_including_output=allocator_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    print(json.dumps(dict(family=args.family, holdout=args.holdout, seed=5120,
                          weight_sha256=fingerprint(weights))), flush=True)
    gpu_weight = weights.cuda()
    for m in (8, 128, 512, 1424):
        print(json.dumps(panel(gpu_weight, m, 5120)), flush=True)


if __name__ == "__main__":
    main()

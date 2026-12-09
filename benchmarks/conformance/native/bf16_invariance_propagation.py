"""Replay exact GEMM under permutations and trace a controlled HC subgraph."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from bf16_integer_decode import merge
from bf16_integer_tiles import allocations, launch, ms
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def fingerprint(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def mismatches(a, b):
    return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())


def deltas(left, right):
    delta = (left.double() - right.double()).abs()
    return {"changed_words": mismatches(left, right), "max_abs": float(delta.max().item()),
            "rms": float(delta.square().mean().sqrt().item())}


def read_weight(root, index, name):
    with safe_open(root / index[name], framework="pt", device="cpu") as shard:
        tensor = shard.get_tensor(name)
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 checkpoint weight: {name}")
    return tensor


def permutations(inputs, weight, reference, generator):
    m, k = inputs.shape
    n = len(weight)
    x = inputs.cuda()
    partial, scales = allocations(m, n, k, 128, wide=True)
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)

    def operate():
        launch(x, weight, partial, scales, 128, wide=True)
        merge(partial, scales, output, wide=True)

    operate()
    canonical_fp = fingerprint(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operate()
    direct_errors = mismatches(output, reference.cuda())
    graph_errors = 0
    changed_fingerprints = []
    for permutation in (torch.arange(m - 1, -1, -1),
                        torch.randperm(m, generator=generator), torch.roll(torch.arange(m), 1)):
        x.copy_(inputs[permutation])
        graph.replay()
        inverse = torch.argsort(permutation).cuda()
        graph_errors += mismatches(output[inverse], reference.cuda())
        changed_fingerprints.append(fingerprint(output))
    x.copy_(inputs)
    for _ in range(8):
        graph.replay()
        graph_errors += mismatches(output, reference.cuda())
    return {"m": m, "eager_errors": direct_errors, "graph_errors": graph_errors,
            "identity_sha256": canonical_fp, "permuted_sha256": changed_fingerprints,
            "restored_sha256": fingerprint(output)}


def prefill(inputs, weight, oracle, generator, m):
    n, k = weight.shape
    peer_input = torch.randn((m, k), generator=generator).bfloat16()
    peer_input[:len(inputs)].copy_(inputs)
    x = peer_input.cuda()
    reference = oracle.cuda()
    partial, scales = allocations(m, n, k, 128, wide=True)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    stock_out = torch.empty_like(out)

    def operate():
        launch(x, weight, partial, scales, 128, wide=True)
        merge(partial, scales, out, wide=True)

    def stock():
        torch.mm(x, weight.T, out=stock_out)

    operate()
    seed_errors = mismatches(out[:len(inputs)], reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operate()
    graph_errors = 0
    for indices in (torch.arange(m - 1, -1, -1), torch.randperm(m, generator=generator)):
        x.copy_(peer_input[indices])
        graph.replay()
        focal_positions = torch.argsort(indices)[:len(inputs)].cuda()
        graph_errors += mismatches(out[focal_positions], reference)
    x.copy_(peer_input)
    graph.replay()
    restored_errors = mismatches(out[:len(inputs)], reference)
    return {
        "m": m, "focals": len(inputs), "seed_errors": seed_errors,
        "graph_errors": graph_errors, "restored_errors": restored_errors,
        "candidate_us": [t * 1000 for t in ms(operate)],
        "stock_us": [t * 1000 for t in ms(stock)],
        "explicit_partial_bytes": m * n * (k // 128) * 20,
    }


def panel(low_cpu, up_cpu):
    generator = torch.Generator().manual_seed(849301)
    n, k = low_cpu.shape
    low, up = low_cpu.cuda(), up_cpu.cuda()
    inputs = torch.randn((32, k), generator=generator).bfloat16()
    inputs[1].abs_()
    inputs[2, 1::2] *= 2**-9
    inputs[3, :k // 2].zero_()
    low_words = words(low_cpu)
    rows = words(inputs)
    exact_result = [
        [exact_dot_bf16(row, column) for column in low_words] for row in rows
    ]
    exact = torch.tensor(exact_result, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    permutation = [permutations(inputs[:m], low, exact[:m], generator) for m in (1, 2, 4, 8, 32)]
    stock_x = torch.randn((1418, k), generator=generator).bfloat16().cuda()
    # Keep one fixed M1 SiLU/up GEMM for all downstream comparisons.
    downstream = []
    stock_x[:len(inputs)].copy_(inputs)
    mixed = torch.nn.functional.linear(stock_x, low)[:len(inputs)]
    def upper(row):
        return torch.nn.functional.linear(torch.nn.functional.silu(row[None]), up)[0]

    for pos, row in enumerate(inputs):
        solo = torch.nn.functional.linear(row.cuda()[None], low)[0]
        exact_y = exact[pos].cuda()
        exact_up = upper(exact_y)
        stock_up = upper(solo)
        mixed_up = upper(mixed[pos])
        downstream.append({
            "row_index": pos, "input_sha256": fingerprint(row),
            "projected_solo_mixed": deltas(solo, mixed[pos]),
            "projected_solo_exact": deltas(solo, exact_y),
            "projected_mixed_exact": deltas(mixed[pos], exact_y),
            "up_solo_mixed": deltas(stock_up, mixed_up),
            "up_solo_exact": deltas(stock_up, exact_up),
            "up_mixed_exact": deltas(mixed_up, exact_up),
            "stock_conflicts": [
                {"column": i, "solo": a, "mixed": b, "exact": ref}
                for i, (a, b, ref) in enumerate(zip(words(solo), words(mixed[pos]), exact_result[pos], strict=True))
                if a != b or a != ref
            ],
        })
    prefill_checks = [prefill(inputs, low, exact, generator, m) for m in (128, 1418)]
    return {"prefill_checks": prefill_checks, "low_sha256": fingerprint(low_cpu), "up_sha256": fingerprint(up_cpu),
            "permutation_checks": permutation, "downstream": downstream}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    result = {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "panels": {}}
    for prefix in ("3.mlp_hyper_connection", "4.attn_hyper_connection"):
        prefix = "model.language_model.layers." + prefix
        low = read_weight(root, index, prefix + ".input_mix_weight_down.weight")
        up = read_weight(root, index, prefix + ".input_mix_weight_up.weight")
        if low.shape != (256, 8192) or up.shape != (8192, 256):
            raise ValueError("unsupported HC subgraph")
        result["panels"][prefix] = panel(low, up)
    print(json.dumps(result, indent=2))
    if any(c["seed_errors"] or c["graph_errors"] or c["restored_errors"]
           for p in result["panels"].values() for c in p["prefill_checks"]):
        raise SystemExit(1)
    if any(c["eager_errors"] or c["graph_errors"] or c["identity_sha256"] != c["restored_sha256"]
           for p in result["panels"].values() for c in p["permutation_checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

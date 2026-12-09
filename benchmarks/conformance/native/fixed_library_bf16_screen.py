"""Compare fixed-shape library GEMM to batched tiles and the exact oracle."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from invariant_bf16_screen import exact_dot_bf16, timing, words


def run(weight_cpu, tile, batch):
    n, k = weight_cpu.shape
    span = ((batch + tile - 1) // tile) * tile
    generator = torch.Generator().manual_seed(1847)
    rows = torch.randn((span, k), generator=generator).to(torch.bfloat16)
    x = rows.cuda()
    w = weight_cpu.cuda()
    y = torch.empty((span, n), device=x.device, dtype=x.dtype)
    y_bmm = torch.empty_like(y)
    x_bmm = x.view(-1, tile, k)
    w_bmm = w.T.expand(len(x_bmm), k, n)
    out_bmm = y_bmm.view(-1, tile, n)

    def fixed():
        for start in range(0, span, tile):
            torch.mm(x[start:start + tile], w.T, out=y[start:start + tile])

    def batched():
        torch.bmm(x_bmm, w_bmm, out=out_bmm)

    def stock():
        torch.mm(x[:batch], w.T, out=stock_out)

    stock_out = torch.empty_like(y[:batch])
    focal = rows[0].cuda()
    held = rows[-1].cuda()
    canonical_input = torch.zeros((tile, k), device=x.device, dtype=x.dtype)
    canonical_input[0].copy_(focal)
    canonical = words(torch.mm(canonical_input, w.T)[0])
    ref = [exact_dot_bf16(words(rows[0]), column) for column in words(weight_cpu)]
    comparisons = []
    for operation, output in ((fixed, y), (batched, y_bmm)):
        operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        for pos in sorted({0, min(tile - 1, batch - 1), batch // 2, batch - 1}):
            x[pos].copy_(held)
            graph.replay()
            changed = words(output[pos])
            x[pos].copy_(focal)
            graph.replay()
            result = words(output[pos])
            operation()
            comparisons.append({
                "route": operation.__name__, "position": pos,
                "canonical_mismatch": sum(a != b for a, b in zip(result, canonical, strict=True)),
                "exact_mismatch": sum(a != b for a, b in zip(result, ref, strict=True)),
                "graph_mismatch": sum(a != b for a, b in zip(result, words(output[pos]), strict=True)),
                "changed_input": changed != result,
            })
            x[pos].copy_(rows[pos])
        del graph
    return {"m": batch, "padded_m": span, "tile": tile, "n": n, "k": k,
            "comparisons": comparisons,
            "fixed_us": timing(fixed), "batched_us": timing(batched), "stock_us": timing(stock)}


def holdout(weight_cpu, operation=None):
    """Test fixed M256 BMM across placements, fresh peers and a final partial tile."""
    tile = 256
    n, k = weight_cpu.shape
    generator = torch.Generator().manual_seed(20261207)
    weights = weight_cpu.cuda()
    weight_words = words(weight_cpu)
    focals = torch.randn((5, k), generator=generator).to(torch.bfloat16)
    focals[1] = focals[1].abs()
    focals[2, 1::2] *= -1
    focals[3, :k // 2] = 0
    focals[4, 1::2] *= 2**-7
    oracle = [
        [exact_dot_bf16(row, column) for column in weight_words] for row in words(focals)
    ]
    digests = [hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest() for row in focals]
    padded = torch.zeros((1, tile, k), device="cuda", dtype=torch.bfloat16)
    padded[0, :len(focals)].copy_(focals)
    matrix = weights.T.unsqueeze(0)

    def execute(inputs, result, actual_rows=None):
        if operation is None:
            torch.bmm(inputs, matrix.expand(len(inputs), k, n), out=result)
        else:
            operation(inputs.view(-1, k)[:actual_rows], weights, result.view(-1, n)[:actual_rows])

    canonical_output = torch.empty((1, tile, n), device="cuda", dtype=torch.bfloat16)
    execute(padded, canonical_output)
    canonical = words(canonical_output[0, :len(focals)])
    receipts = []
    for blocks in (1, 2, 6):
        x = torch.randn((blocks, tile, k), generator=generator).to(device="cuda", dtype=torch.bfloat16)
        y = torch.empty((blocks, tile, n), device="cuda", dtype=torch.bfloat16)
        actual_m = blocks * tile - 118 if blocks == 6 else blocks * tile
        x.view(-1, k)[actual_m:].zero_()
        execute(x, y, actual_m)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            execute(x, y, actual_m)
        for peer_scale in (1, 8):
            x.mul_(peer_scale)
            for index, row in enumerate(focals):
                positions = sorted({index, tile - 1 - index, actual_m - 1 - index})
                x.view(-1, k)[positions] = row.to("cuda")
                graph.replay()
                results = words(y.view(-1, n)[positions])
                execute(x, y, actual_m)
                eager = words(y.view(-1, n)[positions])
                for position, result, repeat in zip(positions, results, eager, strict=True):
                    receipts.append({
                        "blocks": blocks, "actual_m": actual_m, "position": position, "peer_scale": peer_scale, "case": index,
                        "focal_sha256": digests[index],
                        "canonical_mismatch": sum(a != b for a, b in zip(result, canonical[index], strict=True)),
                        "mismatched_words": [
                            {"column": column, "observed": value, "one_tile": one_tile, "exact": exact}
                            for column, (value, one_tile, exact) in enumerate(
                                zip(result, canonical[index], oracle[index], strict=True)
                            ) if value != one_tile
                        ],
                        "exact_mismatch": sum(a != b for a, b in zip(result, oracle[index], strict=True)),
                        "graph_mismatch": sum(a != b for a, b in zip(result, repeat, strict=True)),
                    })
    return receipts


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise SystemExit("expected exactly one gfx1201 device")
    index = json.loads((args.checkpoint_root / "model.safetensors.index.json").read_bytes())["weight_map"]
    names = [
        "model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
    ]
    if args.holdout:
        names += [
            "model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
        ]
    result = {}
    for name in names:
        with safe_open(args.checkpoint_root / index[name], framework="pt", device="cpu") as shard:
            weight = shard.get_slice(name)[:256, :].contiguous() if args.holdout else shard.get_tensor(name)
        if weight.dtype != torch.bfloat16 or tuple(weight.shape) not in {(256, 8192), (512, 2048), (256, 4096), (256, 2048)}:
            raise ValueError("unsupported BF16 descriptor")
        result[name] = {
            "shape": list(weight.shape),
            "weight_sha256": hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "measurements": holdout(weight) if args.holdout else [
                run(weight, tile, m) for tile in (16, 64, 256) for m in (1, 8, 32, 1418)
            ],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

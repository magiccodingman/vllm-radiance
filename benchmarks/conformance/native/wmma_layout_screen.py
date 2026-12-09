"""Matched timing and held-out arithmetic screen for wider fixed WMMA tiles."""

import argparse
import functools
import json
import os
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from fixed_library_bf16_screen import holdout
from invariant_bf16_screen import project, timing, words


LAYOUTS = ((16, 64, 32, 4), (32, 32, 32, 4), (32, 64, 32, 4),
           (32, 64, 64, 4), (64, 32, 32, 4), (64, 64, 32, 4),
           (64, 64, 64, 4), (64, 64, 128, 4), (64, 128, 64, 8))


def launch(layout, x, weight, y):
    tile_m, tile_n, tile_k, warps = layout
    m, k = x.shape
    n = weight.shape[0]
    if k % tile_k or n % tile_n:
        raise ValueError("incomplete K or N tile")
    project[(triton.cdiv(m, tile_m), n // tile_n)](
        x, weight, y, m, n, k, tile_n, tile_k, 2, tile_m,
        num_warps=warps, enable_fp_fusion=False,
    )


def stress(layout):
    tile_k = layout[2]
    inputs = torch.zeros((4, 4 * tile_k), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones((layout[1], inputs.shape[1]), dtype=torch.bfloat16, device="cuda")
    patterns = (
        (0, tile_k, 2 * tile_k),
        (0, 1, 2),
        (0, tile_k - 2, tile_k - 1),
        (0, 2 * tile_k, 3 * tile_k),
    )
    for row, (large, small, opposing) in enumerate(patterns):
        inputs[row, large] = 2**30
        inputs[row, small] = 1
        inputs[row, opposing] = -(2**30)
    output = torch.empty((len(patterns), len(weights)), device="cuda", dtype=torch.bfloat16)
    launch(layout, inputs, weights, output)
    return {
        "exact_word": 0x3F80,
        "term_positions": patterns,
        "observed_words": words(output[:, 0].contiguous()),
    }


def screen(weight_cpu):
    weight = weight_cpu.cuda()
    n, k = weight.shape
    generator = torch.Generator().manual_seed(1847)
    timings = []
    for m in (1, 8, 32, 1418):
        x = torch.randn((m, k), generator=generator).to(device="cuda", dtype=torch.bfloat16)
        output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        stock = timing(lambda: torch.mm(x, weight.T, out=output))
        timings.append({
            "rows": m, "stock_us": stock,
            "layouts": [
                {"layout": layout, "us": timing(functools.partial(launch, layout, x, weight, output))}
                for layout in LAYOUTS
            ],
        })
    finalists = sorted(timings[-1]["layouts"], key=lambda item: item["us"][2])[:2]
    return {"shape": [n, k], "timings": timings, "holdouts": [
        {"layout": item["layout"], "cancellation": stress(item["layout"]), "comparisons": holdout(
            weight_cpu, operation=functools.partial(launch, item["layout"]),
        )} for item in finalists
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    expected = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected:
        raise SystemExit("expected explicit UUID mask")
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = {
        "model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight": (256, 8192),
        "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight": (512, 2048),
    }
    result = {}
    for name, shape in tensors.items():
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weight = shard.get_tensor(name)
        if weight.dtype != torch.bfloat16 or weight.shape != shape:
            raise ValueError(f"unsupported descriptor for {name}")
        result[name] = screen(weight)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

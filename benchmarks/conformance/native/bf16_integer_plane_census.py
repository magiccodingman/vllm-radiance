"""Estimate exact signed radix-128 matrix-core expansion on checkpoint slices."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def planes(matrix, tile):
    raw = matrix.view(torch.int16).to(torch.int32).reshape(len(matrix), -1, tile)
    encoded = (raw >> 7) & 255
    if bool((encoded == 255).any()):
        raise ValueError("nonfinite operand")
    exponent = encoded.clamp(min=1)
    significand = (raw & 127) + (encoded != 0).int() * 128
    min_exp = exponent.masked_fill(significand == 0, 256).amin(-1)
    active = significand.ne(0).any(-1)
    # Normal BF16 significands have eight bits; subnormals may use fewer.
    # Derive exact width of every encoded significand without float logs.
    significand_width = sum((significand >= (1 << bit)).int() for bit in range(8))
    width = (exponent - min_exp[..., None] + significand_width).masked_fill(significand == 0, 0).amax(-1)
    return torch.where(active, (width + 6) // 7, 0)


def panel(weights):
    rng = torch.Generator().manual_seed(84182)
    x = torch.randn((64, weights.shape[1]), generator=rng).bfloat16()
    x[1].abs_()
    x[2, 1::2] *= 2**-9
    stats = []
    for tile in (16, 32, 64, 128):
        a, b = planes(x, tile), planes(weights, tile)
        # Per-cell plane dot count assumes arbitrary plane count for every
        # cell. A conventional uniform GEMM tile uses the cohort's maxima.
        count = a[:, None, :] * b[None, :, :]
        active = count[count != 0]
        cohort_a, cohort_b = a.view(-1, 16, a.shape[-1]), b.view(-1, 16, b.shape[-1])
        uniform = cohort_a.amax(1)[:, None, :] * cohort_b.amax(1)[None, :, :]
        stats.append({"k_tile": tile, "min_pair": int(active.min()), "max_pair": int(active.max()),
                      "mean_pair": float(active.float().mean()),
                      "mean_uniform_16x16_pair": float(uniform.float().mean()),
                      "max_uniform_pair": int(uniform.max())})
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    descriptors = {
        "4.attn_hyper_connection.input_mix_weight_down.weight": (0, 256),
        "0.linear_attn.out_proj.weight": (0, 256),
        "3.self_attn.indexer.index_qk_proj.weight": (512, 640),
        "3.mlp.shared_expert.gate_proj.weight": (0, 256),
    }
    result = {}
    for suffix, (lo, hi) in descriptors.items():
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weights = shard.get_slice(name)[lo:hi].contiguous()
        if weights.dtype != torch.bfloat16:
            raise ValueError("expected BF16 checkpoint data")
        result[suffix] = panel(weights)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

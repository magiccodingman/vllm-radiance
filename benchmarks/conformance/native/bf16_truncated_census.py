"""CPU-only truncated integer interval census on Qwen4 checkpoint-weight slices."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.bf16_truncated_certificate import certified_word, truncate


def words(matrix):
    return [[v & 65535 for v in row] for row in matrix.view(torch.int16).tolist()]


def measure(activations, weights):
    lhs, rhs = words(activations), words(weights)
    oracle = [[exact_dot_bf16(a, b) for b in rhs] for a in lhs]
    records = []
    for a_bits, b_bits in ((7, 7), (14, 14), (14, 21), (21, 14), (20, 20), (21, 21), (28, 28)):
        balanced = (a_bits, b_bits) == (20, 20)
        a_grid = [truncate(a, a_bits, balanced=balanced) for a in lhs]
        b_grid = [truncate(b, b_bits, balanced=balanced) for b in rhs]
        ambiguous = []
        for a, truth in zip(a_grid, oracle, strict=True):
            row_fallback = 0
            for b, expected in zip(b_grid, truth, strict=True):
                observed = certified_word(a, b)
                if observed is None:
                    row_fallback += 1
                elif observed != expected:
                    raise AssertionError("interval admitted a wrong BF16 word")
            ambiguous.append(row_fallback)
        records.append({"lhs_bits": a_bits, "rhs_bits": b_bits, "digit_products": 6 if balanced else (a_bits // 7) * (b_bits // 7),
                        "balanced": balanced,
                        "fallback_by_row": ambiguous, "fallback": sum(ambiguous),
                        "outputs": len(lhs) * len(rhs)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    root = parser.parse_args().checkpoint_root
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    out = {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "cases": {}}
    for suffix in ("4.linear_attn.in_proj_qkv.weight", "4.linear_attn.in_proj_z.weight",
                   "3.self_attn.q_proj.weight", "3.self_attn.k_proj.weight", "3.self_attn.v_proj.weight"):
        key = "model.language_model.layers." + suffix
        with safe_open(root / index[key], framework="pt", device="cpu") as fp:
            matrix = fp.get_slice(key)
            # Select the first output rows without unpacking a full local shard.
            weights = matrix[:64, :].contiguous()
        if weights.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 for {key}")
        rng = torch.Generator().manual_seed(40512)
        activations = torch.randn((8, weights.shape[1]), generator=rng).bfloat16()
        activations[1, 1::2] *= 2**-9
        activations[2, :weights.shape[1] // 2] = 0
        out["cases"][suffix] = {
            "checkpoint_shape": matrix.get_shape(), "weight_slice": [0, len(weights)],
            "weight_sha256": hashlib.sha256(weights.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "measurements": measure(activations, weights),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

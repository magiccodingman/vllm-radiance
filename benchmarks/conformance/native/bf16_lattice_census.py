"""CPU-only exact-lattice census on Qwen4 checkpoint-weight slices."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from qwen_r9700_lab.bf16_lattice_certificate import decode_operands, product_lattice


def encode(rows):
    return [decode_operands([v & 65535 for v in row]) for row in rows.view(torch.int16).tolist()]


def measure(activations, weights):
    lhs, rhs = encode(activations), encode(weights)
    k = weights.shape[1]
    records = []
    for chunk in (16, 64, 128, 512, k):
        partitions = fp32 = fp64 = dot32 = dot64 = 0
        for a in lhs:
            for b in rhs:
                mask32, mask64 = True, True
                for start in range(0, k, chunk):
                    lattice = product_lattice(a[start:start + chunk], b[start:start + chunk])
                    pass32 = lattice.exact_for_normal_accumulation(24, -126, 127)
                    pass64 = lattice.exact_for_normal_accumulation(53, -1022, 1023)
                    fp32 += pass32
                    fp64 += pass64
                    mask32 &= pass32
                    mask64 &= pass64
                    partitions += 1
                dot32 += mask32
                dot64 += mask64
        records.append({"k_tile": chunk, "partitions": partitions, "fp32_partitions": fp32,
                        "fp64_partitions": fp64, "all_fp32_dots": dot32, "all_fp64_dots": dot64,
                        "dots": len(lhs) * len(rhs)})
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
        activations = torch.randn((6, weights.shape[1]), generator=rng).bfloat16()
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

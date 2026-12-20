"""Check the existing beta-rounding witness at Qwen3.5 0.8B TP2 geometry."""

import argparse
import json
from pathlib import Path

import torch
from vllm.third_party.flash_linear_attention.ops import fused_recurrent_gated_delta_rule_packed_decode

from replay_qwen38_recurrent import digest, reference, stats


@torch.inference_mode()
def probe(groups, heads, dim, seed):
    generator = torch.Generator().manual_seed(seed)
    entry = {
        "packed": torch.randn((1, (2 * groups + heads) * dim), generator=generator).bfloat16(),
        "a": (0.5 * torch.randn((1, heads), generator=generator)).bfloat16(),
        "b": torch.linspace(-2, 2, heads).bfloat16().unsqueeze(0),
        "A_log": torch.linspace(-3, -0.5, heads),
        "dt_bias": torch.linspace(-2, 0, heads),
        "entry_state": 0.02 * torch.randn((heads, dim, dim), generator=generator),
        "native_output": torch.empty((heads, dim), dtype=torch.bfloat16),
    }
    packed, a, b, A, dt = (entry[key].cuda() for key in ("packed", "a", "b", "A_log", "dt_bias"))
    initial = entry["entry_state"].cuda()
    state = torch.stack((torch.zeros_like(initial), initial))
    slot = torch.tensor([1], device=packed.device, dtype=torch.int32)
    out = torch.empty((1, 1, heads, dim), dtype=packed.dtype, device=packed.device)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=packed, a=a, b=b, A_log=A, dt_bias=dt, scale=dim**-0.5,
        initial_state=state, out=out, ssm_state_indices=slot, use_qk_l2norm_in_kernel=True,
    )
    rounded_out, rounded_state = reference(entry, heads, groups, rounded_beta=True)
    wide_out, wide_state = reference(entry, heads, groups, rounded_beta=False)
    result = {
        "seed": seed,
        "operand_sha256": {key: digest(entry[key]) for key in entry if key != "native_output"},
        "rounded_vs_unrounded_output": stats(rounded_out, wide_out),
        "rounded_vs_unrounded_next_state": stats(rounded_state, wide_state),
        "native_vs_rounded_output": stats(out[0, 0], rounded_out),
        "native_vs_rounded_next_state": stats(state[1], rounded_state),
        "native_vs_unrounded_output": stats(out[0, 0], wide_out),
        "native_vs_unrounded_next_state": stats(state[1], wide_state),
    }
    rounded_error = result["native_vs_rounded_next_state"]["relative_l2"]
    wide_error = result["native_vs_unrounded_next_state"]["relative_l2"]
    result["discriminates_beta_precision"] = not result["rounded_vs_unrounded_output"]["exact"]
    result["matches_rounded_beta"] = rounded_error < min(1e-5, wide_error)
    result["matches_unrounded_beta"] = wide_error < min(1e-5, rounded_error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    model = json.loads(args.config.read_text())["text_config"]
    if model["model_type"] != "qwen3_5_text" or model["hidden_size"] != 1024:
        raise ValueError("expected the pinned Qwen3.5 0.8B text descriptor")
    dim = model["linear_key_head_dim"]
    heads = model["linear_num_value_heads"] // 2
    groups = model["linear_num_key_heads"] // 2
    if not (dim == model["linear_value_head_dim"] == 128 and heads == groups == 8):
        raise ValueError("unexpected Qwen3.5 TP2 packed recurrence layout")
    if torch.cuda.device_count() != 1:
        raise ValueError("isolated descriptor test requires one ROCm device")
    print(json.dumps({
        "scope": "synthetic operands at checkpoint-derived TP2 descriptor; no live capture",
        "groups": groups, "heads": heads, "head_dimension": dim,
        "seeds": [probe(groups, heads, dim, seed) for seed in (535, 536)],
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check native GDN prefill state at the Qwen4 TP2 chunk boundary."""

import json
import torch

from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices, prepare_chunk_offsets

DIM = 128
KEY_HEADS = 8
VALUE_HEADS = 16
LENGTH = 5129
SPLIT = 2112

def compare(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
            "different_elements": torch.count_nonzero(diff).item(), "elements": diff.numel()}

def run_segment(inputs, state, start, end):
    cu = torch.tensor([0, end - start], device="cuda", dtype=torch.int32)
    return chunk_gated_delta_rule(
        *(item[:, start:end].contiguous() for item in inputs),
        initial_state=state, output_final_state=True, cu_seqlens=cu,
        chunk_indices=prepare_chunk_indices(cu, 64),
        chunk_offsets=prepare_chunk_offsets(cu, 64),
        use_qk_l2norm_in_kernel=True,
    )

@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    for seed in (1234, 4321):
        torch.manual_seed(seed)
        q, k = [torch.randn(1, LENGTH, KEY_HEADS, DIM, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        v = torch.randn(1, LENGTH, VALUE_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        g = -0.1 * torch.rand(1, LENGTH, VALUE_HEADS, device="cuda")
        beta = torch.rand_like(g)
        inputs = (q, k, v, g, beta)
        initial = torch.zeros(1, VALUE_HEADS, DIM, DIM, device="cuda")
        full, full_state = run_segment(inputs, initial, 0, LENGTH)
        repeat, repeat_state = run_segment(inputs, initial, 0, LENGTH)
        first, checkpoint = run_segment(inputs, initial, 0, SPLIT)
        resumed, resumed_state = run_segment(inputs, checkpoint, SPLIT, LENGTH)
        assert full.shape == v.shape and full_state.shape == initial.shape
        assert resumed_state.dtype == full_state.dtype == torch.float32
        assert not torch.count_nonzero(initial)
        torch.testing.assert_close(repeat, full, atol=0, rtol=0)
        torch.testing.assert_close(repeat_state, full_state, atol=0, rtol=0)
        result = {
            "seed": seed, "device": torch.cuda.get_device_name(),
            "length": LENGTH, "split": SPLIT,
            "first_chunk_vs_full_prefix": compare(first, full[:, :SPLIT]),
            "resumed_vs_full_suffix": compare(resumed, full[:, SPLIT:]),
            "final_state": compare(resumed_state, full_state),
        }
        print(json.dumps(result), flush=True)
        for name in ("first_chunk_vs_full_prefix", "resumed_vs_full_suffix", "final_state"):
            assert result[name]["different_elements"] == 0, (seed, name, result[name])

if __name__ == "__main__":
    main()

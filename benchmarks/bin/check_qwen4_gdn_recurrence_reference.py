#!/usr/bin/env python3
"""Check GDN recurrence on gfx1201 against independent FP64 arithmetic."""

import json
import torch

from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule, fused_post_conv_prep,
)

from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

def diff(a, b):
    assert a.shape == b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    a, b = a.float(), b.float()
    delta = (a - b).abs()
    return {"elements": torch.count_nonzero(delta).item(), "max_abs": float(delta.max()),
            "rel_l2": float(delta.norm() / max(a.norm(), b.norm(), 1e-12))}


def reference(q, k, v, g, beta, initial):
    q, k, v, g, beta, initial = (x.cpu().double() for x in (q, k, v, g, beta, initial))
    q, k = (x.repeat_interleave(v.shape[1] // q.shape[1], dim=1) for x in (q, k))
    state = initial[0].clone()
    outputs = []
    for query, key, value, gate, rate in zip(q, k, v, g, beta, strict=True):
        state *= gate.exp()[:, None, None]
        error = value - (state * key[:, None, :]).sum(-1)
        state += (error * rate[:, None])[:, :, None] * key[:, None, :]
        outputs.append((state * query[:, None, :]).sum(-1) * q.shape[-1] ** -0.5)
    return torch.stack(outputs)[None].bfloat16().cuda(), state.float()[None].cuda()

@torch.inference_mode()
def main():
    H, HV, D = 8, 16, 128
    assert torch.cuda.device_count() == 1
    for worker in (0, 1):
        torch.manual_seed(1234 + worker)
        mixed = torch.randn(129, (2 * H + HV) * D, device="cuda", dtype=torch.bfloat16)
        a, b = (0.1 * torch.randn(129, HV, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        A = torch.linspace(-3.0, -0.5, HV, device="cuda")
        dt = torch.linspace(-2.0, 0.0, HV, device="cuda")
        prepared = fused_post_conv_prep(mixed, a, b, A, dt, H, D, D)
        initial = 0.02 * torch.randn(1, HV, D, D, device="cuda")
        for length in (1, 63, 64, 65, 129):
            args = tuple(x[:length].contiguous() for x in prepared)
            expected, state_expected = reference(*args, initial)
            q, k, v, g, beta = (x[None] for x in args)
            chunk, chunk_state = chunk_gated_delta_rule(
                q, k, v, g, beta, initial_state=initial, output_final_state=True,
                use_qk_l2norm_in_kernel=False,
            )
            recurrent, recurrent_states = fused_recurrent_gated_delta_rule_fwd(
                q, k, v, g, beta, scale=D ** -0.5, initial_state=initial, inplace_final_state=False,
            )
            result = {"seed": 1234 + worker, "tokens": length,
                "chunk_output": diff(chunk, expected), "chunk_final_state": diff(chunk_state, state_expected),
                "recurrent_output": diff(recurrent, expected),
                "recurrent_final_state": diff(recurrent_states[-1:], state_expected),
                "last_token_chunk_vs_recurrent": diff(chunk[:, -1:], recurrent[:, -1:])}
            print(json.dumps(result), flush=True)
            assert result["recurrent_output"]["rel_l2"] < 0.0001, result
            assert result["recurrent_final_state"]["rel_l2"] < 0.00001, result
            assert result["chunk_output"]["rel_l2"] < 0.01, result
            assert result["chunk_final_state"]["rel_l2"] < 0.01, result

if __name__ == "__main__":
    main()

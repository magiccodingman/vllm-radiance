#!/usr/bin/env python3
"""Check the installed gfx1201 W4A16 experts against an independent FP32 reference."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
    AiterW4A16ExpertsMonolithic,
    RadianceQuarkW4A16Experts,
    aiter_triton_kernel_w4a16_moe_forward,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
)


def decode(packed, scales, values):
    raw = packed.to(torch.long)
    nibbles = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
    return values[nibbles] * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


def check_width(intermediate):
    device = "cuda"
    experts, hidden, top_k = 256, 2048, 8
    packed = [
        torch.randint(0, 256, (experts, 2 * intermediate, hidden // 2),
                      dtype=torch.uint8, device=device),
        torch.randint(0, 256, (experts, hidden, intermediate // 2),
                      dtype=torch.uint8, device=device),
    ]
    scales = [
        torch.randint(121, 125, (*weight.shape[:-1], weight.shape[-1] // 16),
                      dtype=torch.uint8, device=device)
        for weight in packed
    ]
    layer = torch.nn.Module()
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    # The installed converter reuses parameter storage for the swizzled layout.
    # Keep the reference bytes in independent storage.
    for name, tensor in zip(names, (*packed, *scales), strict=True):
        layer.register_parameter(name, torch.nn.Parameter(tensor.clone(), requires_grad=False))

    backend = Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16
    w1, w2, s1, s2, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        backend, layer, *(getattr(layer, name) for name in names), activation=MoEActivation.SILU,
    )
    config = make_mxfp4_moe_quant_config(backend, s1, s2, layer=layer)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=device)
    lut = torch.cat((lut, -lut))
    evidence = []
    for rows in (1, 8, 64, 256, 2048, 4096):
        activation = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        router = torch.randn(rows, experts, device=device, dtype=torch.float32)
        top_logits, indices = router.topk(top_k, dim=-1)
        probabilities = top_logits.softmax(dim=-1)
        reference = torch.zeros(rows, hidden, device=device)
        for expert in torch.unique(indices).tolist():
            row, slot = torch.where(indices == expert)
            first = decode(packed[0][expert], scales[0][expert], lut)
            second = decode(packed[1][expert], scales[1][expert], lut)
            gate, up = F.linear(activation[row].float(), first).chunk(2, dim=-1)
            output = F.linear(F.silu(gate) * up, second)
            reference.index_add_(0, row, output * probabilities[row, slot, None])
        actual = aiter_triton_kernel_w4a16_moe_forward(
            activation, w1, w2, router, top_k, True,
            activation=MoEActivation.SILU, quant_config=config,
            global_num_experts=experts,
        ).float()
        relative_error = float((actual - reference).norm() / reference.norm())
        evidence.append({"rows": rows, "intermediate_per_rank": intermediate,
                         "relative_error": relative_error, "passed": relative_error < 0.015})
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"result already exists: {args.output}")
    assert not AiterW4A16ExpertsMonolithic._supports_current_device()
    assert RadianceQuarkW4A16Experts._supports_current_device()
    assert RadianceQuarkW4A16Experts._supports_activation(MoEActivation.SILU)
    assert not RadianceQuarkW4A16Experts._supports_activation(MoEActivation.SWIGLUOAI)
    torch.manual_seed(6887)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = check_width(256) + check_width(512)
    passed = all(case["passed"] for case in cases)
    with args.output.open("x") as output:
        json.dump({"passed": passed, "cases": cases}, output, indent=2)
        output.write("\n")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

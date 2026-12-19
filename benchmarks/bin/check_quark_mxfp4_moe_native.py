#!/usr/bin/env python3
"""Check the installed gfx1201 W4A16 experts against an independent FP32 reference."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

from vllm.model_executor.layers.fused_moe.experts import aiter_mxfp4_w4a16_moe as experts
from vllm.model_executor.layers.quantization.quark import quark_moe


def check_dispatch_scope():
    moe = SimpleNamespace(
        moe_backend="auto", activation=MoEActivation.SILU,
        hidden_dim=2048, intermediate_size=512, num_experts=256,
        experts_per_token=8, moe_parallel_config=SimpleNamespace(tp_size=2),
        is_lora_enabled=False,
    )
    model = SimpleNamespace(model_type="qwen3_5_moe")
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=model))
    dispatch = quark_moe._radiance_quark_mxfp4_moe
    with patch.dict("os.environ", {"RADIANCE_QUARK_MXFP4_MOE": "1"}), patch.object(
        quark_moe.current_platform, "is_rocm", return_value=True,
    ), patch.object(quark_moe, "get_current_vllm_config", return_value=config), patch.object(
        experts, "_radiance_rdna4_w4a16_enabled", return_value=True,
    ):
        assert dispatch(moe)
        # vLLM loads Qwen4 checkpoints (config model_type qwen4_moe) as qwen4_exp.
        for model_type, supported in (("qwen4_exp", True), ("qwen4_moe", False), ("qwen3_moe", False)):
            model.model_type = model_type
            assert dispatch(moe) is supported, model_type
        for supported_type in ("qwen3_5_moe", "qwen4_exp"):
            model.model_type = supported_type
            assert dispatch(SimpleNamespace(**(vars(moe) | {
                "moe_parallel_config": SimpleNamespace(tp_size=1),
            })))
            for changes in (
                {"activation": MoEActivation.SWIGLUOAI},
                {"moe_backend": "triton"},
                {"intermediate_size": 256},
                {"moe_parallel_config": SimpleNamespace(tp_size=4)},
                {"is_lora_enabled": True},
            ):
                assert not dispatch(SimpleNamespace(**(vars(moe) | changes))), changes
            with patch.dict("os.environ", {"RADIANCE_QUARK_MXFP4_MOE": "0"}):
                assert not dispatch(moe)


def decode(packed, scales, values):
    raw = packed.to(torch.long)
    nibbles = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
    return values[nibbles] * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


DEFAULT_ROWS = (1, 8, 64, 256, 2048, 4096)


def check_placement(activation, router, forward, baseline):
    """Keep logical rows fixed while changing placement, peers and graph inputs."""
    rows = len(activation)
    permutation = torch.arange(rows - 1, -1, -1, device=activation.device)
    permuted = forward(activation[permutation], router[permutation])[permutation]
    focus = rows // 2
    isolated = forward(activation[focus:focus + 1], router[focus:focus + 1])
    changed_x = activation[permutation].contiguous()
    changed_router = router[permutation].contiguous()
    changed_expected = forward(changed_x, changed_router)
    static_x, static_router = activation.clone(), router.clone()
    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        for _ in range(3):
            forward(static_x, static_router)
    current.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward(static_x, static_router)

    def count(a, b):
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())

    graph.replay()
    initial = count(output, baseline)
    static_x.copy_(changed_x)
    static_router.copy_(changed_router)
    graph.replay()
    changed = count(output, changed_expected)
    static_x.copy_(activation)
    static_router.copy_(router)
    graph.replay()
    return dict(reversed_words=count(permuted, baseline),
                isolated_focal_words=count(isolated, baseline[focus:focus + 1]),
                changed_input_control=count(changed_expected, baseline) > 0,
                graph_words=dict(initial=initial, changed=changed, restored=count(output, baseline)))


def prepare_native_experts(packed, scales):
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
    return w1, w2, config


def check_width(intermediate, row_counts, timing_repeats, *, placement=False):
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
    w1, w2, config = prepare_native_experts(packed, scales)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=device)
    lut = torch.cat((lut, -lut))
    evidence = []
    for rows in row_counts:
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
        def forward(x=activation, scores=router):
            return aiter_triton_kernel_w4a16_moe_forward(
                x, w1, w2, scores, top_k, True,
                activation=MoEActivation.SILU, quant_config=config,
                global_num_experts=experts,
            )

        actual = forward()
        relative_error = float((actual.float() - reference).norm() / reference.norm())
        case = {"rows": rows, "intermediate_per_rank": intermediate,
                "relative_error": relative_error, "passed": relative_error < 0.015}
        if placement and rows > 1:
            replay = check_placement(activation, router, forward, actual)
            case["placement"] = replay
            case["passed"] &= (replay["changed_input_control"] and not replay["reversed_words"]
                               and not replay["isolated_focal_words"] and not any(replay["graph_words"].values()))

        if timing_repeats:
            for _ in range(3):
                forward()
            events = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(timing_repeats)
            ]
            for start, end in events:
                start.record()
                forward()
                end.record()
            torch.cuda.synchronize()
            case["expert_forward_ms"] = [start.elapsed_time(end) for start, end in events]
        evidence.append(case)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dispatch-only", action="store_true")
    parser.add_argument("--rows", type=int, choices=DEFAULT_ROWS, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--rank-widths", type=int, choices=(256, 512), nargs="+", default=(256, 512))
    parser.add_argument("--timing-repeats", type=int, default=0)
    parser.add_argument("--placement", action="store_true")
    args = parser.parse_args()
    if args.timing_repeats < 0:
        parser.error("--timing-repeats must be nonnegative")
    if args.dispatch_only:
        check_dispatch_scope()
        print("Quark MXFP4 dispatch scope: PASS")
        return
    if args.output is None:
        parser.error("--output is required for the GPU oracle")
    if args.output.exists():
        parser.error(f"result already exists: {args.output}")
    assert not AiterW4A16ExpertsMonolithic._supports_current_device()
    assert RadianceQuarkW4A16Experts._supports_current_device()
    assert RadianceQuarkW4A16Experts._supports_activation(MoEActivation.SILU)
    assert not RadianceQuarkW4A16Experts._supports_activation(MoEActivation.SWIGLUOAI)
    torch.manual_seed(6887)
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = [
        case for width in args.rank_widths
        for case in check_width(width, args.rows, args.timing_repeats, placement=args.placement)
    ]
    passed = all(case["passed"] for case in cases)
    with args.output.open("x") as output:
        json.dump({"passed": passed, "cases": cases}, output, indent=2)
        output.write("\n")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

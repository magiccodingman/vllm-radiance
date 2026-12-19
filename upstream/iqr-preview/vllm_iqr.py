"""Explicit, unregistered IQ5R method for the v0.35 TP1 routed layer."""

import torch
from vllm.model_executor.layers.fused_moe.config import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig


class IQ5RMethod(FusedMoEMethodBase):
    def __init__(self, moe, packed):
        super().__init__(moe)
        self.packed = packed

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **kwargs,
    ):
        p = self.moe.moe_parallel_config
        if (
            (p.tp_size, p.dp_size, p.ep_size, p.sp_size, p.pcp_size) != (1, 1, 1, 1, 1)
            or p.enable_eplb
            or p.use_ep
        ):
            raise ValueError("TP1 only")
        if (
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            self.moe.experts_per_token,
        ) != (256, 2048, 512, 8) or self.packed.count != 256:
            raise ValueError("expected Qwen4 35B geometry")
        if (
            self.moe.activation != MoEActivation.SILU
            or params_dtype != torch.bfloat16
            or layer.apply_router_weight_on_input
            or self.moe.has_bias
        ):
            raise ValueError("expected BF16 SwiGLU with output weighting")
        # Keep already loaded device storage alive for the whole graph lifetime.
        layer.iqr_packed = self.packed

    def get_fused_moe_quant_config(self, layer):
        return None

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if shared_experts is not None or shared_experts_input is not None:
            raise ValueError("shared experts must run outside the routed method")
        if topk_ids.size(-1) != 8:
            raise ValueError("expected top-8")
        return layer.iqr_packed(x, topk_ids, topk_weights)


class IQ5RLayerConfig(QuantizationConfig):
    def __init__(self, prefix, packed):
        super().__init__()
        self.prefix = prefix
        self.packed = packed

    def get_name(self):
        return "radiance_iq5r_preview"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        raise ValueError("requires an explicitly loaded IQ5R layer")

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts) or prefix != self.prefix:
            raise ValueError("unbound IQ5R layer")
        return IQ5RMethod(layer.moe_config, self.packed)

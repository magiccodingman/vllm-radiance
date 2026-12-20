"""Explicit, unregistered IQ5R method for the v0.35 TP1/TP2 routed layer."""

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
            (p.tp_size, p.dp_size, p.ep_size, p.sp_size, p.pcp_size) != (self.packed.tp, 1, 1, 1, 1)
            or p.tp_rank != self.packed.rank
            or p.enable_eplb
            or p.use_ep
        ):
            raise ValueError("unsupported expert topology")
        if (
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            self.moe.experts_per_token,
        ) != (256, 2048, 512 // self.packed.tp, 8) or self.packed.count != 256:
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


class IQ5RBlock(torch.nn.Module):
    """Standalone TP1 assembly of the Qwen4 routed and shared MLP branches."""

    def __init__(self, experts, weights, f, layer):
        super().__init__()
        from dense import Dense
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            FusedTopKRouter,
        )

        self.experts = experts
        packed = experts.iqr_packed
        self.router = FusedTopKRouter(8, 256, renormalize=True)

        def load(name):
            return weights[f"blk.{layer}.{name}.weight"]

        for name, rows in (("ffn_gate_inp", 256), ("ffn_gate_shexp", 1)):
            w = load(name)
            if w.encoding != 0 or w.shape != (rows, 2048):
                raise ValueError("invalid BF16 gate")
            t = torch.frombuffer(bytearray(w.read(f, 0)), dtype=torch.bfloat16).view(
                w.shape
            )
            self.register_buffer(name, t.to(packed.device), persistent=False)
        self.gate_up = Dense(packed.plugin, packed.lib, f, load("ffn_gate_up_shexp"))
        self.down = Dense(packed.plugin, packed.lib, f, load("ffn_down_shexp"))

    def forward(self, x):
        logits = torch.nn.functional.linear(x, self.ffn_gate_inp)
        probs, ids = self.router.select_experts(hidden_states=x, router_logits=logits)
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        # vLLM uses -1 on padded rows. Keep fixed-size dispatch buffers,
        # but never use the sentinel as a scatter index or count its result.
        padding = get_moe_padding_mask(x.size(0))
        if padding is not None:
            ids = ids.masked_fill(padding[:, None], 0)
            probs = probs.masked_fill(padding[:, None], 0)
        routed = self.experts.forward_modular(x, probs, ids)
        if padding is not None:
            routed = routed.masked_fill(padding[:, None], 0)
        if self.experts.iqr_packed.tp == 2:
            from vllm.distributed import tensor_model_parallel_all_reduce
            routed = tensor_model_parallel_all_reduce(routed)
        # The shared branch is replicated. Add it once after reducing routed partials.
        gate, up = self.gate_up(x).chunk(2, -1)
        shared = self.down(torch.nn.functional.silu(gate) * up)
        return (
            routed
            + shared * torch.nn.functional.linear(x, self.ffn_gate_shexp).sigmoid()
        )


def make_experts(packed, layer):
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

    parallel = FusedMoEParallelConfig(
        tp_size=packed.tp,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=packed.rank,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=512,
        num_local_experts=256,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device=packed.device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
    )
    manager = ExpertMapManager(2048, 8, 256, 0, None, parallel, "linear", False)
    prefix = f"language_model.model.layers.{layer}.mlp.experts.routed_experts"
    experts = RoutedExperts(
        prefix, torch.bfloat16, config, IQ5RLayerConfig(prefix, packed), manager
    )

    return experts

#!/usr/bin/env python3
"""Enable the AITER Triton W4A16 expert path for Qwen3.5 and Qwen4 Quark MXFP4 on gfx1201.

Adapted from jkuepker's GGZ14/vllm-mxfp4 PR #21. vLLM 0.34 already owns
the backend oracle, gate/up interleave, precision config and unclamped SiLU.
"""

import sysconfig
from pathlib import Path

from _patchlib import apply


def main():
    layers = Path(sysconfig.get_paths()["purelib"]) / "vllm/model_executor/layers"
    experts = layers / "fused_moe/experts/aiter_mxfp4_w4a16_moe.py"
    quark = layers / "quantization/quark/quark_moe.py"
    aiter = layers.parents[2] / "aiter/ops/triton/moe/moe_op_gemm_a16w4.py"
    apply(
        aiter,
        "    else:\n        block_n = 512\n        num_warps = 8\n\n    ret = {",
        '''    else:
        block_n = 512
        num_warps = 8

    # Radiance gfx1201 Qwen expert prefill tiles
    import os

    if (
        os.environ.get("RADIANCE_QUARK_MXFP4_MOE") == "1"
        and get_arch() == "gfx1201"
        and block_m >= 64
        and (n, k) in {(512, 2048), (1024, 2048), (2048, 256), (2048, 512)}
    ):
        block_n = 256 if block_m == 64 else 128
        block_k = 128
        num_warps = 8

    ret = {''',
        "Radiance gfx1201 Qwen expert prefill tiles",
        "AITER W4A16 prefill tiling",
    )

    apply(
        experts,
        "def aiter_triton_kernel_w4a16_moe_forward(",
        """def _radiance_rdna4_w4a16_enabled() -> bool:
    import os

    if os.environ.get("RADIANCE_QUARK_MXFP4_MOE") != "1":
        return False
    from vllm.platforms.rocm import on_gfx1201

    return on_gfx1201() and rocm_aiter_ops.is_rdna_aiter_enabled()


def aiter_triton_kernel_w4a16_moe_forward(""",
        "def _radiance_rdna4_w4a16_enabled(",
        "AITER W4A16 RDNA guard",
    )
    apply(
        experts,
        "    assert quant_config is not None and rocm_aiter_ops.is_enabled()",
        """    assert quant_config is not None and (
        rocm_aiter_ops.is_enabled() or _radiance_rdna4_w4a16_enabled()
    )""",
        "or _radiance_rdna4_w4a16_enabled()",
        "AITER W4A16 invocation on RDNA",
    )
    tail = (
        "            score_mode=score_mode,\n"
        "            input_ids=input_ids,\n"
        "            hash_indices_table=hash_indices_table,\n"
    )
    modern_tail = (
        tail
        + "            activation_config=self.activation_config,\n"
        + "            routing_replay_out=routing_replay_out,\n"
        + "        )\n"
    )
    legacy_tail = tail + "        )\n"
    tail = modern_tail if modern_tail in experts.read_text() else legacy_tail
    apply(
        experts,
        tail,
        tail + """

class RadianceQuarkW4A16Experts(AiterW4A16ExpertsMonolithic):
    @staticmethod
    def _supports_current_device() -> bool:
        return _radiance_rdna4_w4a16_enabled()

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU
""",
        "class RadianceQuarkW4A16Experts(",
        "Scoped Quark W4A16 experts class",
    )
    apply(
        quark,
        '        elif self.ocp_mx_scheme == "w_mxfp4_a_mxfp4":\n'
        "            # W4A4: MXFP4 weights + MXFP4 activations",
        '''        elif self.ocp_mx_scheme == "w_mxfp4_a_mxfp4" and (
            _radiance_quark_mxfp4_moe(moe)
        ):
            # Radiance Quark MXFP4 experts retain packed weights with BF16 activations.
            from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
                RadianceQuarkW4A16Experts,
            )
            from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
                Mxfp4MoEKernelOracle,
            )

            oracle = Mxfp4MoEKernelOracle(moe, kMxfp4Static)
            self.mxfp4_backend, self.experts_cls = oracle.return_or_raise(
                Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16,
                kernel_classes=[RadianceQuarkW4A16Experts],
                activation_key=None,
            )
            self.input_dtype = None
            self.ocp_mx_scheme = OCP_MX_Scheme.from_quant_dtype(None, self.weight_dtype)
        elif self.ocp_mx_scheme == "w_mxfp4_a_mxfp4":
            # W4A4: MXFP4 weights + MXFP4 activations''',
        "Radiance Quark MXFP4 experts retain packed weights",
        "Quark W4A4 expert dispatch",
    )
    dispatch = '''def _radiance_quark_mxfp4_moe(moe: FusedMoEConfig) -> bool:
    import os

    if os.environ.get("RADIANCE_QUARK_MXFP4_MOE") != "1" or not current_platform.is_rocm():
        return False
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        RadianceQuarkW4A16Experts,
        _radiance_rdna4_w4a16_enabled,
    )

    model = get_current_vllm_config().model_config.hf_config
    return (
        _radiance_rdna4_w4a16_enabled()
        and RadianceQuarkW4A16Experts._supports_activation(moe.activation)
        and moe.moe_backend == "auto"
        and getattr(model, "model_type", None) in ("qwen3_5_moe", "qwen4_exp")
        and (moe.hidden_dim, moe.intermediate_size, moe.num_experts, moe.experts_per_token)
        == (2048, 512, 256, 8)
        and moe.moe_parallel_config.tp_size in (1, 2)
        and not moe.is_lora_enabled
    )


class QuarkOCP_MX_MoEMethod(QuarkMoEMethod):'''
    # Patch-only builds may already contain the Qwen3.5-only function.
    # Match its full body so unrelated dispatch changes fail closed.
    previous = dispatch.replace(
        'in ("qwen3_5_moe", "qwen4_exp")', '== "qwen3_5_moe"'
    )
    source = quark.read_text()
    anchor = "class QuarkOCP_MX_MoEMethod(QuarkMoEMethod):"
    if "def _radiance_quark_mxfp4_moe(" in source:
        anchor = previous
    apply(quark, anchor, dispatch, dispatch, "Quark W4A16 dispatch scope")


if __name__ == "__main__":
    main()

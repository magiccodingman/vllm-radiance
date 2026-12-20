"""Opt-in TP1 and TP2 loader for the IQ5R research image."""

import ctypes
import os
from pathlib import Path
from unittest.mock import patch

import torch
from dense import Dense
from ple import bind_ple
from projections import QKV, PackedLinear, gdn_ba
from radiance_iqr import index
from rank_planes import RankPlane
from routed import Routed
from vllm.model_executor.model_loader import BaseModelLoader, register_model_loader
from vllm_iqr import IQ5RBlock, make_experts

PLUGIN = "/build/radiance_home/kernels/libr4d.so"


class Head:
    def __init__(self, op):
        self.op = op

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("unexpected logits bias")
        return self.op(x.contiguous())


def remaining(f, weights):
    def value(key):
        w = weights[key]
        if w.encoding not in (0, 1):
            raise ValueError(key)
        dtype = torch.int64 if w.encoding else torch.bfloat16
        return torch.frombuffer(bytearray(w.read(f, 0)), dtype=dtype).view(w.shape)

    yield "embed_tokens.weight", value("token_embd.weight")
    hc = {
        "down": "input_mix_weight_down",
        "up": "input_mix_weight_up",
        "norm": "hc_norm",
        "inject": "block_inject_weight",
    }
    for key, name in hc.items():
        if key != "inject":
            yield (
                f"hyper_connection_mixer.{name}.weight",
                value(f"output_hc_{key}.weight"),
            )
    for i in range(40):
        b = f"blk.{i}."
        p = f"layers.{i}."
        for kind, target in (("attn", "attn"), ("ffn", "mlp")):
            for key, name in hc.items():
                yield (
                    p + target + "_hyper_connection." + name + ".weight",
                    value(b + kind + "_hc_" + key + ".weight"),
                )
        if b + "ssm_ab.weight" in weights:
            for key, name in (
                ("ssm_a_log", "A_log"),
                ("ssm_dt.bias", "dt_bias"),
                ("ssm_conv1d.weight", "conv1d.weight"),
                ("ssm_norm.weight", "norm.weight"),
            ):
                yield p + "linear_attn." + name, value(b + key)
            ba = gdn_ba(f, weights[b + "ssm_ab.weight"])
            for name, part in zip("ba", ba.chunk(2), strict=True):
                yield p + f"linear_attn.in_proj_{name}.weight", part
        else:
            for key, name in (
                ("attn_q_norm", "q_norm"),
                ("attn_k_norm", "k_norm"),
                ("qsa_qk", "indexer.index_qk_proj"),
                ("qsa_q_norm", "indexer.q_layernorm"),
                ("qsa_k_norm", "indexer.k_layernorm"),
            ):
                yield p + "self_attn." + name + ".weight", value(b + key + ".weight")
        if b + "ple_mult" in weights:
            for key, name in (
                ("conv", "conv1d"),
                ("key", "key_proj"),
                ("value", "value_proj"),
                ("norm_conv", "norm_conv"),
                ("norm_key", "norm_key"),
                ("norm_query", "norm_query"),
            ):
                yield p + "ple." + name + ".weight", value(b + "ple_" + key + ".weight")
            for key, name in (
                ("mult", "layer_multipliers"),
                ("offsets", "ngram_heads_offsets"),
                ("vocab_sizes", "ngram_heads_vocab_sizes"),
            ):
                yield p + "ple.ple_embedding." + name, value(b + "ple_" + key)


@register_model_loader("iq5r_preview")
class Loader(BaseModelLoader):
    def download_model(self, model_config):
        raise ValueError("local checkpoint only")

    def create_model(self, vllm_config, model_config, prefix=""):
        from vllm.models.qwen4_exp.amd import model as impl

        if (
            vllm_config.parallel_config.tensor_parallel_size not in (1, 2)
            or vllm_config.parallel_config.world_size != vllm_config.parallel_config.tensor_parallel_size
            or not vllm_config.engram_config.disk_offload
            or model_config.dtype != torch.bfloat16
            or not model_config.multimodal_config.language_model_only
            or (
                not model_config.enforce_eager
                and (
                    vllm_config.compilation_config.mode.value != 0
                    or vllm_config.compilation_config.cudagraph_mode.name
                    != "FULL_DECODE_ONLY"
                )
            )
        ):
            raise ValueError(
                "requires eager or decode graph TP1/TP2 BF16 text-only disk preview"
            )
        original = impl.Qwen4ExpDecoderLayer.__init__

        def construct(layer, *args, **kwargs):
            with patch.object(impl, "Qwen4ExpSparseMoeBlock", torch.nn.Identity):
                original(layer, *args, **kwargs)
            if layer.use_sequence_parallel or layer.use_hc_sequence_parallel:
                raise ValueError("sequence parallel unsupported")

        with patch.object(impl.Qwen4ExpDecoderLayer, "__init__", construct):
            return super().create_model(vllm_config, model_config, prefix)

    @torch.no_grad()
    def load_weights(self, model, model_config):
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()

        def part(weight, sections=None):
            return RankPlane(weight, rank, sections) if tp == 2 else weight

        lm = model.language_model
        core = lm.model
        assert len(core.layers) == 40 and all(
            isinstance(l.mlp, torch.nn.Identity) for l in core.layers
        )
        plugin = ctypes.CDLL(PLUGIN)
        adapter = ctypes.CDLL("/routed.so")
        host = ctypes.CDLL("/oracle.so")
        (path,) = Path(os.getenv("IQR_RAD_DIR", "/models")).glob("*.rad")
        with path.open("rb") as f:
            w = index(f)
            for i, l in enumerate(core.layers):
                b = f"blk.{i}."

                def linear(key, b=b):
                    sections = (2048, 2048, 4096, 4096) if key == "ssm_inz" else None
                    return PackedLinear(
                        plugin, adapter, f, part(w[b + key + ".weight"], sections),
                        reduce=tp == 2 and sections is None,
                    )

                if hasattr(l, "linear_attn"):
                    l.linear_attn.in_proj_qkvz = linear("ssm_inz")
                    l.linear_attn.out_proj = linear("ssm_out")
                else:
                    l.self_attn.qkv_proj = PackedLinear(plugin, adapter, f, part(QKV(w, i), (8192, 512, 512)))
                    l.self_attn.o_proj = linear("attn_output")
                if b + "ple_mult" in w:
                    bind_ple(
                        l.ple.ple_embedding.ngram_embedding,
                        f,
                        w[b + "ple_ngram.weight"],
                    )
            loaded = core.load_weights(remaining(f, w))
            missing = {
                k
                for k, _ in core.named_parameters()
                if k not in loaded and ".ngram_embedding." not in k
            }
            if missing:
                raise ValueError(sorted(missing)[:10])
            del lm.lm_head.weight
            lm.lm_head.quant_method = Head(
                Dense(plugin, adapter, f, part(w["output.weight"], (248320,)))
            )
            from tier import selection

            host_bytes = 0
            for i, l in enumerate(core.layers):
                packed = Routed(
                    PLUGIN, "/routed.so", host, f, w, i, list(range(256)), workers=8,
                    cold=selection(i, w), tp=tp, rank=rank,
                )
                host_bytes += sum(t.nbytes for t in packed.storage if t.is_cpu)
                l.mlp = IQ5RBlock(make_experts(packed, i), w, f, i)
                if i % 5 == 4:
                    print("packed", i + 1, torch.cuda.memory_allocated(), flush=True)
            if os.getenv("IQR_STAGE"):
                from staging import pool

                pool.prepare()
            if host_bytes:
                print("IQPLACED", host_bytes, torch.cuda.memory_allocated(), flush=True)

            if os.getenv("IQR_MARKS") == "1":
                from clock_marks import install

                install(core)

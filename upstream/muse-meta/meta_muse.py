"""Isolated vLLM 0.35 plugin for original Muse text weight blocks on TP1/TP2."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader import BaseModelLoader, register_model_loader

from packed import decode, linear


def register():
    register_model_loader("meta_muse")(MuseLoader)


class PackedLinear(LinearMethodBase):
    def __init__(self, nv):
        self.nv = nv

    def create_weights(
        self, layer, input_size_per_partition, output_partition_sizes, **kwargs
    ):
        k = input_size_per_partition
        n = sum(output_partition_sizes)
        if k % 256 or n % 32:
            raise ValueError((layer.prefix, k, n))
        layer.register_buffer("codes", torch.empty(n, k // 2, dtype=torch.uint8))
        layer.register_buffer(
            "scales",
            torch.empty(
                n,
                k // (16 if self.nv else 256),
                dtype=torch.float32 if self.nv else torch.float16,
            ),
        )
        layer.register_buffer(
            "offsets", None if self.nv else torch.empty_like(layer.scales)
        )

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("unexpected Muse bias")
        if hasattr(layer, "mx_kernel"):
            return layer.mx_kernel.apply_weights(layer, x, bias)
        return linear(x, layer.codes, layer.scales, layer.offsets)


class PackedConfig(QuantizationConfig):
    def __init__(self, nv):
        super().__init__()
        self.nv = nv

    def get_name(self):
        return "meta_muse"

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
        return cls(config["nv"])

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return PackedLinear(self.nv)
        return None


class Shards:
    def __init__(self, path, nv):
        self.path = Path(path)
        self.nv = nv
        self.files = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]

    def get(self, key):
        with safe_open(self.path / self.files[key], framework="pt", device="cpu") as sh:
            return sh.get_tensor(key)

    def block(self, name, rank=0, tp=1, axis=0):
        def part(suffix):
            t = self.get(name + "." + suffix)
            if t.shape[axis] % tp:
                raise ValueError((name, t.shape))
            return t.chunk(tp, dim=axis)[rank].contiguous()

        q = part("weight" if self.nv else "weight_packed")
        s = part("weight_scale")
        if self.nv:
            g = self.get(name + ".weight_scale_2")
            if g.numel() != 1 or s.dtype != torch.float8_e4m3fn:
                raise ValueError(name)
            return q, s.float() * g.float(), None
        return q, s, part("weight_offset")


def pieces(name):
    stem, leaf = name.rsplit(".", 1)
    parts = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "output_gate_proj": ["gate_proj"],
    }.get(leaf, [leaf])
    return [stem + "." + p for p in parts]


class MuseLoader(BaseModelLoader):
    def download_model(self, model_config):
        raise ValueError("local models only")

    def create_model(self, vllm_config, model_config, prefix=""):
        old = vllm_config.quant_config
        if old is not None:
            raise ValueError("conflicting quantization")
        vllm_config.quant_config = PackedConfig(
            model_config.hf_config.muse_format == "NVFP4"
        )
        try:
            return super().create_model(vllm_config, model_config, prefix)
        finally:
            vllm_config.quant_config = old

    @torch.no_grad()
    def load_weights(self, model, model_config):
        from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

        if not isinstance(model, MuseGlimmerForCausalLM) or model.has_vision:
            raise ValueError("Only Muse text targets are supported")
        fmt = model_config.hf_config.muse_format
        if fmt not in ("INT4", "NVFP4"):
            raise ValueError(fmt)
        rank, tp = (
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
        if tp not in (1, 2):
            raise ValueError(tp)
        src = Shards("/original", fmt == "NVFP4")
        count = 0
        for name, module in model.named_modules():
            if not isinstance(getattr(module, "quant_method", None), PackedLinear):
                continue
            axis = int(name.endswith((".down_proj", ".o_proj")))
            start = 0
            for piece in pieces(name):
                q, s, z = src.block(
                    piece.replace("model.", "model.language_model.", 1), rank, tp, axis
                )
                end = start + len(q)
                for dest, val in [
                    (module.codes, q),
                    (module.scales, s),
                    (module.offsets, z),
                ]:
                    if dest is None and val is None:
                        continue
                    if val.shape != dest[start:end].shape or val.dtype != dest.dtype:
                        raise ValueError(piece)
                    dest[start:end].copy_(val)
                start = end
                count += 1
            if start != len(module.codes):
                raise ValueError(name)
            if name.endswith(("layers.0.self_attn.qkv_proj", "layers.0.mlp.down_proj")):
                from packed import check_tile

                check_tile(module.codes, module.scales, module.offsets)
        if count != 416:
            raise ValueError(count)
        for name, p in model.named_parameters():
            key = name.replace("model.", "model.language_model.", 1)
            if name in ("lm_head.weight", "model.embed_tokens.weight"):
                q, s, z = src.block(key.removesuffix(".weight"), rank, tp)
                if p.shape != (len(q), q.shape[1] * 2):
                    raise ValueError(name)
                for i in range(0, len(q), 1024):
                    a = slice(i, i + 1024)
                    p[a].copy_(
                        decode(
                            q[a].cuda(), s[a].cuda(), None if z is None else z[a].cuda()
                        )
                    )
            else:
                if "norm" not in name:
                    raise ValueError(name)
                value = src.get(key)
                if value.shape != p.shape:
                    raise ValueError(name)
                p.copy_(value)
        print("Muse packed W4A16 loaded", fmt, rank, count, flush=True)
        if os.getenv("MUSE_MX_EXPERIMENT") == "1":
            from mx import convert

            stats = torch.stack(
                [
                    convert(m)
                    for m in model.modules()
                    if isinstance(getattr(m, "quant_method", None), PackedLinear)
                ]
            ).sum(0)
            print(
                "Muse MX W4A8 weight relative L2",
                rank,
                (stats[0] / stats[1]).sqrt().item(),
                flush=True,
            )

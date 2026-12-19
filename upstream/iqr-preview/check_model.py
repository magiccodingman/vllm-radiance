"""Run only inside the isolated single-device IQ5R preview container."""

import os

import iqr_loader
import torch
from vllm import LLM, SamplingParams

torch.set_num_threads(1)
assert torch.cuda.device_count() == 1
if os.environ.get("IQR_TRACE") == "1":

    def check(module, inputs, output):
        torch.cuda.synchronize()
        if isinstance(output, torch.Tensor) and not torch.isfinite(output).all().item():
            raise ValueError(f"nonfinite {type(module).__name__} {output.shape}")

    def trace(module, inputs):
        torch.cuda.synchronize()
        print(
            "enter", type(module).__name__, getattr(module, "layer_idx", ""), flush=True
        )

    original = iqr_loader.Loader.load_weights

    def diagnostic(self, model, model_config):
        original(self, model, model_config)
        for layer in model.language_model.model.layers:
            for part in (
                layer,
                layer.mlp,
                getattr(layer, "linear_attn", None),
                getattr(layer, "self_attn", None),
            ):
                if part is not None:
                    part.register_forward_pre_hook(trace)
                    part.register_forward_hook(check)

    iqr_loader.Loader.load_weights = diagnostic
    route = iqr_loader.Routed.__call__

    def checked(self, x, ids, probs):
        if (
            not torch.isfinite(x).all().item()
            or not torch.isfinite(probs).all().item()
            or ids.min().item() < 0
            or ids.max().item() >= self.count
        ):
            raise ValueError(
                (
                    "invalid routing",
                    x.shape,
                    ids.min().item(),
                    ids.max().item(),
                    torch.isfinite(x).all().item(),
                )
            )
        return route(self, x, ids, probs)

    iqr_loader.Routed.__call__ = checked

llm = LLM(
    model="/model",
    trust_remote_code=True,
    tokenizer_mode="qwen4",
    language_model_only=True,
    load_format="iq5r_preview",
    dtype="bfloat16",
    enforce_eager=True,
    max_model_len=4096,
    max_num_seqs=2,
    max_num_batched_tokens=1024,
    kv_cache_dtype="fp8",
    kv_cache_memory_bytes=1610612736,
    attention_backend="TRITON_ATTN",
    engram_config={
        "cpu_offload": True,
        "disk_offload": True,
        "disk_offload_reader": "io_uring",
    },
    hf_overrides={"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}},
)
print(
    llm.generate(
        ["The capital of France is"], SamplingParams(temperature=0, max_tokens=16)
    )[0]
    .outputs[0]
    .text
)

"""Controlled full-vocabulary forward comparisons. Text only, teacher forced."""

from weights import Source, ROOT
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    MuseGlimmerTextConfig,
    MuseGlimmerTextRotaryEmbedding,
)
import torch
import torch.nn.functional as F


def load(mod, src, prefix):
    values = {k: src.get(prefix + k, "cuda") for k in mod.state_dict()}
    mod.load_state_dict(values, strict=True, assign=True)


def project(src, h, mode, head=None):
    out = []
    for start in range(0, src.config["vocab_size"], 8192):
        w = (
            src.get("lm_head.weight", "cuda", slice(start, start + 8192))
            if head is None
            else head[start : start + 8192]
        )
        if mode == "head8":
            g = w.float().unflatten(-1, (-1, 128))
            scale = (
                (g.abs().amax(-1, keepdim=True) / 127)
                .clamp_min(1e-20)
                .bfloat16()
                .float()
            )
            w = ((g / scale).round().clamp(-127, 127) * scale).flatten(-2).bfloat16()
        out.append(F.linear(h, w))
    logits = torch.cat(out, -1) * src.config["output_multiplier"]
    cap = src.config["final_logit_softcapping"]
    return (cap * torch.tanh(logits / cap)).float()

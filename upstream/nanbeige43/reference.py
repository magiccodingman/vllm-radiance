"""FP32 next-token control on the original BF16 tensors, independent of Radiance."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from cases import make

torch.set_num_threads(7)
weights = {}
for f in Path("/target").glob("*.safetensors"):
    weights.update(load_file(str(f)))
inputs = make(Tokenizer.from_file("/target/tokenizer.json"))
x = weights["model.embed_tokens.weight"][
    torch.tensor([a + [0] * (max(map(len, inputs)) - len(a)) for a in inputs])
].float()


def norm(x, k):
    return F.rms_norm(x, (3072,), weights[k + ".weight"].float(), 1e-5)


ang = torch.outer(
    torch.arange(x.size(1)), 120000000.0 ** (-torch.arange(0, 128, 2) / 128)
)
ang = torch.cat((ang, ang), 1)


def rotate(z):
    a, b = z.chunk(2, -1)
    return z * ang.cos() + torch.cat((-b, a), -1) * ang.sin()


for loop in range(2):
    for i in range(22):
        prefix = f"model.layers.{i}."

        def lin(z, k):
            return F.linear(z, weights[prefix + k + ".weight"].float())

        y = norm(x, prefix + "input_layernorm")
        q, k, v = [
            lin(y, "self_attn." + name + "_proj")
            .view(*x.shape[:2], -1, 128)
            .transpose(1, 2)
            for name in "qkv"
        ]
        h = F.scaled_dot_product_attention(
            rotate(q),
            rotate(k).repeat_interleave(6, 1),
            v.repeat_interleave(6, 1),
            is_causal=True,
        )
        x = x + lin(h.transpose(1, 2).flatten(2), "self_attn.o_proj")
        y = norm(x, prefix + "post_attention_layernorm")
        x = x + lin(
            F.silu(lin(y, "mlp.gate_proj")) * lin(y, "mlp.up_proj"), "mlp.down_proj"
        )
    x = norm(x, "model.norm")
z = F.linear(
    x[range(len(inputs)), [len(a) - 1 for a in inputs]],
    weights["lm_head.weight"].float(),
)
assert torch.isfinite(z).all()
s, ids = z.log_softmax(1).topk(5)
print(json.dumps(dict(ids=ids.tolist(), scores=s.tolist())))

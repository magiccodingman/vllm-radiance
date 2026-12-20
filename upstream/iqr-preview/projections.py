"""TP1 and TP2 packed projection adapters for the pinned Qwen4 IQ5R preview."""

import torch
from dense import Dense


def gdn_ba(f, weight):
    if weight.encoding != 0 or weight.shape != (64, 2048):
        raise ValueError("unexpected A/B pair")
    ab = torch.frombuffer(bytearray(weight.read(f, 0)), dtype=torch.bfloat16)
    return ab.view(2, 32, 2048).flip(0).view(64, 2048)


class QKV:
    """Join raw rows before fragment packing so each activation is quantized once."""

    encoding = 6
    shape = (9216, 2048)

    def __init__(self, weights, layer):
        self.parts = tuple(
            weights[f"blk.{layer}.attn_{name}.weight"] for name in ("qg", "k", "v")
        )
        for w, n in zip(self.parts, (8192, 512, 512), strict=True):
            if w.encoding != self.encoding or w.shape != (n, 2048):
                raise ValueError("unexpected gated attention layout")

    def read(self, f, plane):
        return b"".join(w.read(f, plane) for w in self.parts)


class PackedLinear(torch.nn.Module):
    """vLLM parallel linear return convention, bias-free and explicit output reduction."""

    def __init__(self, plugin, adapter, f, weight, *, reduce=False):
        super().__init__()
        self.reduce = reduce
        self.op = Dense(plugin, adapter, f, weight)

    def forward(self, x):
        out = self.op(x.contiguous())
        if self.reduce:
            from vllm.distributed import tensor_model_parallel_all_reduce
            out = tensor_model_parallel_all_reduce(out)
        return out, None

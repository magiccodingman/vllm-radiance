"""Replay the same saved QKV tensors under explicit BLAS choices. No model edits."""

import json

import torch
from torch.nn.functional import scaled_dot_product_attention

from device_bound import bound
from repeat import digest


@torch.inference_mode()
def run():
    bound()
    q, k, v, kw, ref = torch.load(
        "scratch/layer0-sdpa.pt", map_location="cuda", weights_only=True
    )
    assert kw["attn_mask"] is None and kw["dropout_p"] == 0.0 and kw["is_causal"]
    for choice in [None, "cublas", "cublaslt", "cublas"]:
        blas = torch.backends.cuda.preferred_blas_library(choice)
        out = scaled_dot_product_attention(q, k, v, **kw)
        scale = kw["scale"] ** 0.5
        K, V = (
            t.float().repeat_interleave(q.size(1) // t.size(1), dim=1) for t in (k, v)
        )
        pre = (q.float() * scale) @ (K.transpose(-1, -2) * scale)
        mask = torch.ones(pre.shape[-2:], device="cuda", dtype=torch.bool).triu(1)
        prob = pre.masked_fill(mask, float("-inf")).softmax(-1)
        post = prob @ V
        print(
            json.dumps(
                {
                    "choice": choice,
                    "blas": str(blas),
                    "sha": [
                        digest(t)[:16]
                        for t in (q, k, v, out, pre, prob, post, post.bfloat16())
                    ],
                    "changed": int((out != ref).sum()),
                    "max_delta": float((out - ref).abs().max()),
                    "manual": int((post.bfloat16() != out).sum()),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    run()

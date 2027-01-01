"""Capture a synthetic layer-zero SDPA call and replay independently."""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from device_bound import bound
from repeat import digest, run


def probe(path, tag):
    if tag.startswith("sample"):
        original = F.scaled_dot_product_attention

        def sample(q, k, v, **kw):
            out = original(q, k, v, **kw)
            if not hasattr(sample, "done"):
                print(
                    tag,
                    "sdpa",
                    *(digest(t)[:16] for t in (q, k, v, out)),
                    kw,
                    flush=True,
                )
                sample.done = True
            return out

        F.scaled_dot_product_attention = sample
        try:
            run("tracecpu_" + tag)
        finally:
            F.scaled_dot_product_attention = original
        return
    if tag == "capture":
        original = F.scaled_dot_product_attention

        def observe(q, k, v, **kw):
            out = original(q, k, v, **kw)
            if not path.exists():
                with path.open("xb") as f:
                    torch.save((q, k, v, kw, out), f)
                print("captured", digest(out), flush=True)
            return out

        F.scaled_dot_product_attention = observe
        try:
            run("tracecpu_sdpa")
        finally:
            F.scaled_dot_product_attention = original
        return
    bound()
    q, k, v, kw, ref = torch.load(path, map_location="cuda", weights_only=True)
    assert kw.get("dropout_p") == 0 and kw["attn_mask"] is None and kw["is_causal"]
    print(
        "operands",
        [(list(t.shape), list(t.stride()), digest(t)) for t in (q, k, v)],
        kw,
        flush=True,
    )

    @torch.no_grad()
    def replay():
        out = F.scaled_dot_product_attention(q, k, v, **kw)
        return [
            digest(out),
            int((out != ref).sum()),
            float((out.float() - ref.float()).abs().max()),
        ]

    x, w, y = torch.load(
        path.with_name("layer0-output.pt"), map_location="cuda", weights_only=True
    )
    projected = F.linear(x, w)
    results = {
        "projection_inputs": [digest(x), digest(w)],
        "projection_ref": digest(y),
        "projection_replay": digest(projected),
        "projection_changes": int((projected != y).sum()),
        "tag": tag,
        "target": digest(ref),
        "normal": replay(),
        "repeat": replay(),
    }
    with sdpa_kernel(SDPBackend.MATH):
        results["math"] = replay()
        torch.use_deterministic_algorithms(True)
        results["det"] = replay()
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    probe(Path("scratch/layer0-sdpa.pt"), sys.argv[1])

"""Calibration-only channel matching at Muse's two residual branch outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from floor import (
    ROOT,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
    load,
)
from hidden import forward_layer

from candidate import Candidate
from device_bound import bound
from fast_decode import read
from pricing.prices import BASE, BASE_SHA, OLD

NAMES = {
    "attn_post": "post_attention_layernorm",
    "ffn_post": "post_feedforward_layernorm",
}


def factors(terms, mode):
    # Preserve any exact zero channel. Require independent half-sample
    # agreement and clip relative changes to the observed local range.
    xx, xy, yy = terms.unbind(1)
    if mode == "power":
        ratio = (yy / xx.clamp_min(1e-20)).sqrt()
    elif mode == "fit":
        ratio = xy / xx.clamp_min(1e-20)
    else:
        raise ValueError(mode)
    a, b = ratio - 1
    ok = (xx > 1e-12).all(0) & (yy > 1e-12).all(0) & (a * b > 0)
    adjustment = a.sign() * torch.minimum(a.abs(), b.abs()).clamp(max=0.03)
    return torch.where(ok, adjustment, 0)


def modified(base, name):
    from copy import copy

    _, mode, group = name.split("_")
    assert mode in ("power", "fit") and group in ("attn", "ffn", "all")
    path = Path("refit") / f"norm_{mode}.npz"
    c = copy(base)
    assert c.sha == BASE_SHA
    c.data = np.memmap(c.path, dtype="u1", mode="c")
    patched = {}
    with np.load(path, allow_pickle=False) as data:
        assert str(data["__sha256__"]) == BASE_SHA
        for i in range(52):
            for site in NAMES:
                if group != "all" and not site.startswith(group):
                    continue
                key = f"blk.{i}.{site}.weight"
                frac = torch.from_numpy(data[key])
                orig = c.read(key)
                assert (
                    orig.shape == frac.shape
                    and torch.isfinite(frac).all()
                    and frac.abs().max() <= 0.03
                )
                new = orig.float() + (1 + orig.float()) * frac
                (dst,) = c.arrays(key)
                dst[:] = new.bfloat16().view(torch.uint8).numpy()
                patched[key] = name
    c.sha = hashlib.sha256(path.read_bytes() + name.encode()).hexdigest()
    return c, patched


@torch.inference_mode()
def fit():
    bound()
    c = Candidate("INT4", OLD / BASE)
    assert c.sha == BASE_SHA
    data = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"]
    )
    ids = torch.tensor(
        np.frombuffer(data, dtype="<i4").copy().reshape(128, 1024)[1::4],
        device="cuda",
        dtype=torch.long,
    )
    src = Source("INT4")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    states = model.embed_tokens.embed_norm(c.vocab("token_embd.weight").cuda()[ids])
    trial = states.clone()
    result = {mode: {"__sha256__": c.sha} for mode in ("power", "fit")}
    for i, layer in enumerate(model.layers):
        args = (
            cfg.layer_rope_theta[i],
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None,
            rope,
            1024,
        )

        def one_pass(xs, layer=layer, args=args):
            outputs = {k: [] for k in NAMES}

            def collect(branch_name):
                def hook(module, inputs, out):
                    outputs[branch_name].append(out)

                return hook

            handles = [
                layer.get_submodule(n).register_forward_hook(collect(k))
                for k, n in NAMES.items()
            ]
            for x in xs.split(4):
                x.copy_(forward_layer(layer, x, *args))
            for h in handles:
                h.remove()
            layer.to_empty(device="meta")
            return outputs

        load(layer, src, f"model.language_model.layers.{i}.")
        ref = one_pass(states)
        params = {}
        for key, d in c.plan.items():
            if not key.startswith(f"blk.{i}."):
                continue
            parts = d["pieces"]
            for p, t in zip(
                parts, read(c, key).split([p["shape"][0] for p in parts]), strict=True
            ):
                params[p["tensor"].split(f"layers.{i}.")[1]] = t
        layer.load_state_dict(params, strict=True, assign=True)
        actual = one_pass(trial)
        for site in NAMES:
            key = f"blk.{i}.{site}.weight"
            terms = torch.zeros(
                2, 3, cfg.hidden_size, device="cuda", dtype=torch.float64
            )
            for j, (q, r) in enumerate(zip(actual[site], ref[site], strict=True)):
                x, y = q.float(), r.float()
                terms[j % 2] += torch.stack(
                    [(a * b).sum((0, 1)) for a, b in ((x, x), (x, y), (y, y))]
                )
            assert torch.isfinite(terms).all()
            for mode, store in result.items():
                store[key] = factors(terms, mode).float().cpu().numpy()
        del ref, actual, params
        print(i, torch.cuda.max_memory_allocated(), flush=True)
    for mode, store in result.items():
        assert len(store) == 105
        with Path(f"refit/norm_{mode}.npz").open("xb") as f:
            np.savez(f, **store)


if __name__ == "__main__":
    fit()

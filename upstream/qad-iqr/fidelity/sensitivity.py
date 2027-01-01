"""Estimate swap effects with the gradient of full-vocabulary teacher KL."""

import hashlib
import json
import sys
from copy import copy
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
    project,
)
from hidden import forward_layer

from candidate import Candidate
from device_bound import bound
from layer_prices import bind
from pricing import tiers
from pricing.prices import OLD


def score(tier):
    bound()
    dest = Path(f"evaluation/{tier}-sensitivity.json")
    assert not dest.exists()
    raw = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    assert (
        fingerprint
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"]
    )
    rows = np.arange(3, 128, 8)
    ids = torch.tensor(
        np.frombuffer(raw, dtype="<i4").reshape(128, 1024)[rows, :512], device="cuda"
    ).long()
    base = Candidate("INT4", OLD / f"{tier}-plus.rad")
    assert base.sha == tiers.PINS[tier]
    src = Source("INT4")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval().requires_grad_(False)
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    pool = tiers.donors()
    choices = tiers.choices(tier, base.obj, pool)
    donors = {}
    for name, obj in pool.items():
        c = copy(base)
        c.obj = obj
        c.data = np.memmap(obj.path, dtype="u1", mode="c")
        donors[name] = c

    def args(i):
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        return (cfg.layer_rope_theta[i], window, rope, 1024)

    def weights(i):
        params = {}
        for key in base.plan:
            if key.startswith(f"blk.{i}."):
                bind(params, key, base, i, True)
        return params

    x = teacher = model.embed_tokens.embed_norm(
        base.vocab("token_embd.weight").cuda()[ids]
    )
    history = []
    for i, layer in enumerate(model.layers):
        history.append(x.cpu())
        load(layer, src, f"model.language_model.layers.{i}.")
        teacher = forward_layer(layer, teacher, *args(i))
        layer.to_empty(device="meta")
        layer.load_state_dict(weights(i), strict=True, assign=True)
        if i == 0:
            test = x.detach().requires_grad_()
            g = torch.autograd.grad(forward_layer(layer, test, *args(i)).sum(), test)[0]
            assert torch.isfinite(g).all()
            del test, g
        x = forward_layer(layer, x, *args(i))
        assert not x.requires_grad and not teacher.requires_grad
        layer.to_empty(device="meta")
        print("history", i, torch.cuda.max_memory_allocated(), flush=True)

    model.norm.load_state_dict(
        {"weight": base.read("output_norm.weight").cuda()}, assign=True
    )
    head = base.vocab("output.weight").cuda()
    sample = x[:, 7::8].reshape(-1, x.shape[-1])
    target = teacher[:, 7::8].reshape_as(sample)
    upstream = torch.zeros_like(x)
    parts = []
    losses = []
    for a, b in zip(sample.split(64), target.split(64), strict=True):
        z = a.detach().requires_grad_()
        p = project(src, model.norm(b), "weights", head).log_softmax(-1)
        q = project(src, model.norm(z), "weights", head).log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        parts.append(torch.autograd.grad(kl.sum(), z)[0])
        losses.extend(kl.detach().tolist())
    upstream[:, 7::8] = torch.cat(parts).reshape_as(x[:, 7::8])
    del head, p, q, teacher, parts
    report = {
        "base": base.sha,
        "rows": rows.tolist(),
        "calibration": fingerprint,
        "losses": losses,
        "prices": {},
    }
    for i in reversed(range(len(model.layers))):
        layer = model.layers[i]
        params = weights(i)
        layer.load_state_dict(params, strict=True, assign=True)
        z = history.pop().cuda().requires_grad_()
        y = forward_layer(layer, z, *args(i))
        grad = torch.autograd.grad(y, z, upstream)[0]
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        y = y.detach()
        for key, name in choices.items():
            if not key.startswith(f"blk.{i}."):
                continue
            trial = params.copy()
            bind(trial, key, donors[name], i, True)
            layer.load_state_dict(trial, strict=True, assign=True)
            changed = forward_layer(layer, z.detach(), *args(i))
            delta = ((y.float() - changed.float()) * upstream.float()).sum(-1)
            assert torch.isfinite(delta).all()
            report["prices"][key] = [
                name,
                delta.sum(-1).tolist(),
                delta.square().sum(-1).tolist(),
            ]
            del trial
        upstream = grad
        layer.to_empty(device="meta")
        del params
        print("adjoint", i, torch.cuda.max_memory_allocated(), flush=True)
    assert set(report["prices"]) == set(choices)
    with dest.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    score(sys.argv[1])

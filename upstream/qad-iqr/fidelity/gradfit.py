"""One bounded teacher-KL update to existing IQ3R row scales. Research only."""

import argparse
import hashlib
import json
import time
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

from asymmetric import projections, verify_vocab
from candidate import Candidate
from device_bound import bound
from refit.fit import check


def block_args(cfg, i, rope):
    window = cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
    return cfg.layer_rope_theta[i], window, rope, 1024


@torch.no_grad()
def cache_inputs(cand, src, cfg, model, rope, ids):
    embed = cand.vocab("token_embd.weight").cuda()
    current = [model.embed_tokens.embed_norm(embed[row]) for row in ids.split(1)]
    del embed
    teacher = [x.clone() for x in current]
    cache = [[x.cpu() for x in current]]
    for i, layer in enumerate(model.layers):
        args = block_args(cfg, i, rope)
        load(layer, src, f"model.language_model.layers.{i}.")
        teacher = [forward_layer(layer, x, *args) for x in teacher]
        layer.to_empty(device="meta")
        cand.load_layer(layer, i)
        layer.cuda().requires_grad_(False)
        current = [forward_layer(layer, x, *args) for x in current]
        cache.append([x.cpu() for x in current])
        layer.to_empty(device="meta")
        print("forward", i, "elapsed", round(time.monotonic() - START, 2), flush=True)
    load(model.norm, src, "model.language_model.norm.")
    targets = [model.norm(x) for x in teacher]
    model.norm.load_state_dict(
        {"weight": cand.read("output_norm.weight").cuda()}, assign=True
    )
    model.norm.requires_grad_(False)
    return cache, targets


def terminal_gradient(src, cand, norm, last, targets):
    head = cand.vocab("output.weight").cuda().detach()
    gradients = []
    total_kl = torch.zeros((), dtype=torch.float64, device="cuda")
    for x, ref in zip(last, targets, strict=True):
        pieces = []
        for a, b in zip(x[0].split(64), ref[0].split(64), strict=True):
            with torch.no_grad():
                teacher_logp = project(src, b, "weights", head).log_softmax(-1)
                p = teacher_logp.exp()
            z = a.cuda().requires_grad_(True)
            out = project(src, norm(z.unsqueeze(0))[0], "weights", head)
            kl = (p * (teacher_logp - out.log_softmax(-1))).sum()
            total_kl += kl.detach().double()
            pieces.append(torch.autograd.grad(kl, z)[0])
        gradients.append(torch.cat(pieces).unsqueeze(0))
    check(torch.isfinite(total_kl), "nonfinite KL")
    print(
        "calibration mean KL (fp32 training loss)",
        total_kl.item() / (len(last) * last[0].size(1)),
        flush=True,
    )
    return gradients


def reverse_layer(cand, i, layer, inputs, expected, upstream, args):
    cand.load_layer(layer, i)
    layer.cuda().requires_grad_(False)
    groups = projections(cand, i)
    params = {}
    handles = []

    def multiply(module, inputs, output):
        return (output.float() * params[module]).to(output.dtype)

    for key, names in groups.items():
        for name in names:
            proj = layer.get_submodule(name)
            check(proj not in params, name)
            params[proj] = torch.ones(
                proj.weight.size(0),
                device="cuda",
                dtype=torch.float32,
                requires_grad=True,
            )
            handles.append(proj.register_forward_hook(multiply))
    halves = {
        m: torch.zeros((2, len(p)), device="cuda", dtype=torch.float32)
        for m, p in params.items()
    }
    previous = []
    try:
        for j, (x, target, adjoint) in enumerate(
            zip(inputs, expected, upstream, strict=True)
        ):
            state = x.cuda().requires_grad_(True)
            y = forward_layer(layer, state, *args)
            check(
                torch.equal(y.detach(), target.cuda()),
                f"baseline replay mismatch at {i}/{j}",
            )
            dx, *ds = torch.autograd.grad(
                y, (state, *params.values()), grad_outputs=adjoint
            )
            previous.append(dx)
            for m, g in zip(params, ds, strict=True):
                halves[m][j % 2].add_(g)
    finally:
        for hook in handles:
            hook.remove()
    results = {}
    for key, names in groups.items():
        values = torch.cat([halves[layer.get_submodule(name)] for name in names], 1)
        results[key] = values.cpu().numpy().astype(np.float64)
    layer.to_empty(device="meta")
    return previous, results


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


def update(cand, gradients, step):
    """RMS precondition per matrix, shrink noisy coordinates and cap the change."""
    patch = {"__sha256__": np.array(cand.sha)}
    stats = {}
    for key, (a, b) in gradients.items():
        check(np.isfinite(a).all() and np.isfinite(b).all(), key)
        g = (a + b) / 2
        spread = (a - b) / 2
        rms = np.mean(g * g) ** 0.5
        change = -step * g / np.sqrt(rms**2 + spread**2 + 1e-30)
        change = np.clip(change, -3 * step, 3 * step)
        planes = cand.arrays(key)
        old = planes[1].view("<f4")
        check(len(planes) == 5 and old.shape == g.shape, key)
        patch[key] = (old * (1 + change)).astype("<f4")
        check(np.isfinite(patch[key]).all() and (patch[key] > 0).all(), key)
        stats[key] = {
            "cosine": cosine(a, b),
            "rms": float(rms),
            "sign_agreement": float(np.mean(a * b > 0)),
            "relative_rms": float(np.mean(change**2) ** 0.5),
        }
    return patch, stats


def run(opts):
    check(0 < opts.step < 0.1 and not opts.output.exists(), opts.output)
    src = Source("INT4")
    cand = Candidate("INT4", opts.model)
    verify_vocab(cand, src)
    raw = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"],
        "calibration",
    )
    rows = np.linspace(0, 127, 8, dtype=int)
    ids = torch.tensor(
        np.frombuffer(raw, dtype="<i4").reshape(128, 1024)[rows], device="cuda"
    ).long()
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    check(cfg.sliding_window >= 1024, "window")
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval().requires_grad_(False)
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    cache, targets = cache_inputs(cand, src, cfg, model, rope, ids)
    adjoints = terminal_gradient(src, cand, model.norm, cache[-1], targets)
    del targets
    gradients = {}
    for i in reversed(range(len(model.layers))):
        adjoints, result = reverse_layer(
            cand,
            i,
            model.layers[i],
            cache[i],
            cache[i + 1],
            adjoints,
            block_args(cfg, i, rope),
        )
        cache.pop()
        gradients.update(result)
        a, b = np.concatenate(list(result.values()), axis=1)
        check(np.isfinite(a).all() and np.isfinite(b).all(), i)
        print(
            "reverse",
            i,
            "agreement",
            cosine(a, b),
            "elapsed",
            round(time.monotonic() - START, 2),
            "peak",
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    patch, stats = update(cand, gradients, opts.step)
    a, b = np.concatenate(list(gradients.values()), axis=1)
    report = {
        "sha": cand.sha,
        "step": opts.step,
        "rows": rows.tolist(),
        "cosine": cosine(a, b),
        "sign_agreement": float(np.mean(a * b > 0)),
        "matrices": stats,
    }
    print("overall agreement", report["cosine"], report["sign_agreement"], flush=True)
    check(len(gradients) == 312, "static site count")
    opts.output.with_suffix(".stats.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    with opts.output.with_suffix(".gradients.npz").open("xb") as f:
        np.savez(f, **{k: g.astype(np.float32) for k, g in gradients.items()})
    with opts.output.open("xb") as f:
        np.savez(f, **patch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=float, default=0.002)
    options = parser.parse_args()
    START = time.monotonic()
    bound()
    run(options)

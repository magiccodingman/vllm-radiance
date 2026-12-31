"""Fit existing Muse static scales to teacher projections on separate histories."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from candidate import Candidate
from device_bound import bound
from floor import (
    ROOT,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
    load,
)
from hidden import forward_layer

from refit.fit import SITES, check


def verify_vocab(candidate, src):
    for key, origin in [
        ("output.weight", "lm_head.weight"),
        ("token_embd.weight", "model.language_model.embed_tokens.weight"),
    ]:
        for packed, source in zip(candidate.arrays(key), src.raw(origin), strict=True):
            ref = source.contiguous().view(torch.uint8).numpy().reshape(-1)
            check(np.array_equal(ref, packed), f"vocabulary mismatch {key}")
    print("both INT4 vocabulary planesets matched source", flush=True)


def projections(candidate, layer_idx):
    groups = {}
    for suffix in SITES:
        key = f"blk.{layer_idx}.{suffix}.weight"
        plan = candidate.plan[key]
        names = []
        for piece in plan["pieces"]:
            prefix = f"model.language_model.layers.{layer_idx}."
            name = piece["tensor"]
            check(name.startswith(prefix) and name.endswith(".weight"), name)
            names.append(name[len(prefix) : -len(".weight")])
        groups[key] = names
    return groups


def observe(layer, x, names, args):
    captures = {}

    def save(name, output):
        check(name not in captures and torch.is_tensor(output), name)
        captures[name] = output.detach().clone()

    handles = [
        layer.get_submodule(name).register_forward_hook(
            lambda mod, inputs, output, name=name: save(name, output)
        )
        for name in names
    ]
    try:
        y = forward_layer(layer, x, *args)
    finally:
        for handle in handles:
            handle.remove()
    check(len(captures) == len(names), "projection hook missing")
    return y, captures


@torch.inference_mode()
def run(opts):
    start = time.monotonic()
    check(not opts.output.exists(), opts.output)
    source = Source("INT4")
    cand = Candidate("INT4", opts.model)
    verify_vocab(cand, source)
    raw = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"],
        "calibration",
    )
    rows = np.linspace(0, 127, 16, dtype=int)
    ids = torch.tensor(
        np.frombuffer(raw, dtype="<i4").reshape(128, 1024)[rows], device="cuda"
    ).long()
    cfg = MuseGlimmerTextConfig.from_pretrained(source.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    check(cfg.sliding_window >= 1024, "context too short")
    with torch.device("meta"):
        teacher = MuseGlimmerTextModel(cfg).eval()
        student = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    embedding = cand.vocab("token_embd.weight").cuda()
    clean = [teacher.embed_tokens.embed_norm(embedding[x]) for x in ids.split(2)]
    actual = [s.clone() for s in clean]
    del embedding
    patch = {"__sha256__": np.array(cand.sha)}
    for i, (full, packed) in enumerate(
        zip(teacher.layers, student.layers, strict=True)
    ):
        load(full, source, f"model.language_model.layers.{i}.")
        cand.load_layer(packed, i)
        packed.cuda()
        groups = projections(cand, i)
        names = [n for group in groups.values() for n in group]
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        args = (cfg.layer_rope_theta[i], window, rope, 1024)
        products = {}
        for j in range(len(clean)):
            clean[j], t = observe(full, clean[j], names, args)
            actual[j], s = observe(packed, actual[j], names, args)
            for name in names:
                a, b = s.pop(name).float(), t.pop(name).float()
                check(a.shape == b.shape and a.ndim == 3, name)
                stats = torch.stack(
                    [
                        (a * b).sum((0, 1), dtype=torch.float64),
                        a.square().sum((0, 1), dtype=torch.float64),
                    ]
                )
                if name in products:
                    products[name].add_(stats)
                else:
                    products[name] = stats
            del a, b
        full.to_empty(device="meta")
        packed.to_empty(device="meta")
        for key, pieces in groups.items():
            num, den = torch.cat([products[n] for n in pieces], dim=1).cpu().numpy()
            check(np.isfinite(num).all() and np.isfinite(den).all(), key)
            raw = np.divide(num, den, out=np.ones_like(num), where=den > 0)
            ratio = raw.clip(0.85, 1.15).astype(np.float32)
            planes = cand.arrays(key)
            old = planes[1].view("<f4")
            check(len(planes) == 5 and old.shape == ratio.shape, key)
            patch[key] = old * ratio
            check(np.isfinite(patch[key]).all() and (patch[key] > 0).all(), key)
            print(
                key,
                "rms",
                float(np.sqrt(np.mean((ratio - 1) ** 2))),
                "clipped",
                int(((raw < 0.85) | (raw > 1.15)).sum()),
                "zero",
                int((den == 0).sum()),
            )
        print(
            "completed",
            i,
            time.monotonic() - start,
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
        tmp = opts.output.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, **patch)
        if i + 1 == opts.layers:
            break
    check(len(patch) == 1 + opts.layers * len(SITES), "missing layers")
    tmp.rename(opts.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, default=52, choices=range(1, 53))
    options = parser.parse_args()
    bound()
    run(options)

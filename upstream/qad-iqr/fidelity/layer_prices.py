"""Measure the effect of each eligible swap on the complete decoder block."""

import argparse
import hashlib
import json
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
)
from hidden import forward_layer

from candidate import Candidate
from device_bound import bound
from pricing import propagate, tiers
from pricing.prices import BASE, BASE_SHA, HIGH, KV, LOW, OLD, WIDE, donor, width
from refit.fit import SITES


def bind(params, key, cand, i, fast):
    if fast:
        from fast_decode import read

        v = read(cand, key)
    else:
        v = cand.read(key).cuda()
    parts = cand.plan[key]["pieces"]
    for part, w in zip(parts, v.split([p["shape"][0] for p in parts]), strict=True):
        assert list(w.shape) == part["shape"]
        params[part["tensor"].split(f"layers.{i}.")[1]] = w


@torch.inference_mode()
def measure(fast=False, tier=None, downstream=False):
    bound()
    path = Path(
        f"evaluation/{tier}-prices.json" if tier else "evaluation/layer-prices.json"
    )
    pending = {}
    if downstream:
        if not tier:
            raise ValueError("require pinned tier")
        path = Path(f"evaluation/{tier}-propagation.json")
        manifest = json.loads(Path(f"/models/{tier}-block.json").read_text())
        selected = set(manifest["changed"])
    assert not path.exists()
    src = Source("INT4")
    base = Candidate("INT4", OLD / (f"{tier}-plus.rad" if tier else BASE))
    assert base.sha == (tiers.PINS[tier] if tier else BASE_SHA)
    pool = tiers.donors() if tier else {n: donor(n) for n in (LOW, HIGH, KV, WIDE)}
    choices = tiers.choices(tier, base.obj, pool) if tier else {}
    donors = {}
    for name in pool:
        c = copy(base)
        c.obj = pool[name]
        c.data = np.memmap(c.obj.path, dtype="u1", mode="c")
        donors[name] = c
    raw = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert (
        digest
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"]
    )
    rows = np.arange(7, 128, 16)
    ids = torch.tensor(
        np.frombuffer(raw, dtype="<i4").reshape(128, 1024)[rows], device="cuda"
    ).long()
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    x = model.embed_tokens.embed_norm(base.vocab("token_embd.weight").cuda()[ids])
    report = {
        "base": base.sha,
        "rows": rows.tolist(),
        "calibration": digest,
        "prices": {},
    }
    for i, layer in enumerate(model.layers):
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        args = (cfg.layer_rope_theta[i], window, rope, 1024)
        load(layer, src, f"model.language_model.layers.{i}.")
        target = forward_layer(layer, x, *args)
        outputs = {}
        if downstream:
            propagate.advance(pending, layer, args, target, i, forward_layer, report)
            touched = []
        layer.to_empty(device="meta")
        params = {}
        for k in base.plan:
            if k.startswith(f"blk.{i}."):
                bind(params, k, base, i, fast)

        def compute(
            p, label, outputs=outputs, layer=layer, x=x, args=args, target=target
        ):
            layer.load_state_dict(p, strict=True, assign=True)
            y = forward_layer(layer, x, *args)
            if downstream:
                outputs[label] = y
            return propagate.relative(y, target)

        original = compute(params, "control")
        joint = params.copy()
        for site in (*SITES, "attn_output"):
            key = f"blk.{i}.{site}.weight"
            if tier:
                if key not in choices:
                    continue
                name = choices[key]
            else:
                bits = width(base.obj, key)
                name = (
                    WIDE
                    if site == "attn_output"
                    else KV
                    if site in ("attn_k", "attn_v")
                    else (HIGH if bits == 3 else LOW)
                )
                new = width(donor(name), key)
                if new == bits:
                    continue
                if name == WIDE:
                    assert bits == 5 and new in (6, 7)
                else:
                    assert (bits, new) == {HIGH: (3, 4), LOW: (4, 3), KV: (4, 5)}[name]
            trial = params.copy()
            bind(trial, key, donors[name], i, fast)
            gain = original - compute(trial, key)
            if downstream and key in selected:
                if manifest["weights"][key][0] != name:
                    raise ValueError("donor mismatch")
                touched.append(key)
                joint.update({k: v for k, v in trial.items() if v is not params[k]})
            assert torch.isfinite(gain).all()
            report["prices"][key] = [name, gain.tolist()]
            del trial
        layer.to_empty(device="meta")
        if downstream:
            if touched:
                compute(joint, "joint")
                layer.to_empty(device="meta")
            else:
                outputs["joint"] = outputs["control"]
            propagate.record(report, i, 0, outputs, target, touched)
            if i < 51:
                pending[i] = (outputs, touched)
        del joint, params
        x = target
        print(i, len(report["prices"]), torch.cuda.max_memory_allocated(), flush=True)
    if downstream:
        assert not pending and selected == {
            k for block in report["blocks"].values() for k in block[0]["keys"]
        }
        report["joint_sha256"] = manifest["sha256"]
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--tier", choices=tiers.PINS)
    parser.add_argument("--downstream", action="store_true")
    args = parser.parse_args()
    measure(args.fast, args.tier, args.downstream)
